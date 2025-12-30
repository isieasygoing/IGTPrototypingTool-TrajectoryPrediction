package algorithm;

import ai.onnxruntime.*;
import com.google.gson.Gson;
import com.google.gson.JsonObject;
import util.Quaternion;
import util.Vector3D;
import util.Matrix3D;

import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.FloatBuffer;
import java.util.*;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Predicts future trajectory of tools using an ONNX LSTM model.
 */
public class TrajectoryPredictor {
    private static final Logger logger = Logger.getLogger(TrajectoryPredictor.class.getName());
    private static final String MODEL_PATH = "/model/trajectory_model.onnx";
    private static final String SCALER_PATH = "/model/scaler_params.json";
    private static final int SEQUENCE_LENGTH = 10;
    private static final int FEATURES = 7; // x, y, z, qx, qy, qz, qw
    private static final int PREDICTION_STEPS = 5;

    /**
     * Toggle for rotation feature engineering (set via JVM -D flags):
     * -Digt.pred.relQuat=true  -> relative quaternion qRel = conj(qPrev) ⊗ qCurr
     * -Digt.pred.relQuat=false -> legacy component-wise subtraction dq = qCurr - qPrev
     */
    // NOTE: the effective mode is resolved from scaler_params.json (rotation_mode) unless overridden by the JVM property.

    /**
     * How to interpret the model output.
     * <ul>
     *   <li>RAW: model outputs are already in measurement units (deltas in mm / frame).</li>
     *   <li>DENORM: model outputs are normalized and must be denormalized using scaler mean/std.</li>
     *   <li>AUTO: pick RAW vs DENORM by comparing output delta magnitude to recent measured deltas.</li>
     * </ul>
     */
    private enum OutputScaleMode { RAW, DENORM, AUTO }

    /**
     * Preferred config:
     * -Digt.pred.outputScale=auto|raw|denorm
     *
     * Backward compatible:
     * -Digt.pred.outputDenorm=true/false (overrides outputScale)
     */
    private static final OutputScaleMode OUTPUT_SCALE_MODE = parseOutputScaleMode();

    // Backward-compatible boolean (used only if user explicitly sets -Digt.pred.outputDenorm=...)
    private static final Optional<Boolean> LEGACY_OUTPUT_DENORM_FLAG = parseLegacyOutputDenormFlag();

    // Adjust default: sign fix should normally be on unless explicitly disabled.
    private static final boolean APPLY_QUATERNION_SIGN_FIX =
            Boolean.parseBoolean(System.getProperty("igt.pred.quatSignFix", "true"));

    /** Debug: log model output deltas (raw and denormalized) at most once per second. */
    private static final boolean DEBUG_MODEL_OUTPUT_DELTAS =
            Boolean.parseBoolean(System.getProperty("igt.pred.debugModelDeltas", "false"));

    private static final long DEBUG_LOG_THROTTLE_MS = 1000;

    // Auto mode parameters
    private static final int AUTO_DELTA_WINDOW = 5; // compare against last N measured deltas
    private static final double AUTO_MIN_REF_LEN = 1e-6;
    private static final long AUTO_REEVAL_THROTTLE_MS = 2000;

    /**
     * If the measured step length is below this threshold (mm per frame), treat the tool as "still" and do NOT
     * re-resolve AUTO output scale, to avoid flipping toward the smallest output when motion slows down.
     */
    private static final double AUTO_STILL_REF_LEN_MM =
            Double.parseDouble(System.getProperty("igt.pred.autoStillMm", "0.8"));

    private OrtEnvironment env;
    private OrtSession session;
    private double[] mean;
    private double[] std;
    private boolean isInitialized = false;
    private long lastDebugLogMs = 0L;

    private OutputScaleMode autoChosenMode = null; // resolved mode for AUTO
    private long lastAutoEvalMs = 0L;

    private static TrajectoryPredictor instance;

    private TrajectoryPredictor() {
        initialize();
    }

    public static TrajectoryPredictor getInstance() {
        if (instance == null) {
            instance = new TrajectoryPredictor();
        }
        return instance;
    }

    /**
     * Quaternion input mode as used during training/preprocessing.
     * dq   = component-wise subtraction (legacy)
     * qrel = relative quaternion conj(qPrev) ⊗ qCurr
     */
    private enum RotationMode { DQ, QREL }

    // If the user sets -Digt.pred.relQuat, it overrides the model/scaler metadata.
    private static final Optional<Boolean> REL_QUAT_OVERRIDE = parseOptionalBoolean("igt.pred.relQuat");

    private static Optional<Boolean> parseOptionalBoolean(String key) {
        String v = System.getProperty(key);
        if (v == null) return Optional.empty();
        return Optional.of(Boolean.parseBoolean(v));
    }

    private RotationMode rotationModeFromScaler = null;

    private void initialize() {
        try {
            // Load Scaler Params
            try (InputStream is = getClass().getResourceAsStream(SCALER_PATH)) {
                if (is == null) {
                    logger.severe("Scaler params not found at " + SCALER_PATH);
                    return;
                }
                Gson gson = new Gson();
                JsonObject json = gson.fromJson(new InputStreamReader(is), JsonObject.class);

                mean = gson.fromJson(json.get("mean"), double[].class);
                std = gson.fromJson(json.get("std"), double[].class);

                // Optional metadata:
                // rotation_mode: "dq" (legacy) or "qrel" (relative quaternion)
                if (json.has("rotation_mode") && json.get("rotation_mode").isJsonPrimitive()) {
                    String rm = json.get("rotation_mode").getAsString();
                    if (rm != null) {
                        rm = rm.trim().toLowerCase(Locale.ROOT);
                        rotationModeFromScaler = rm.equals("qrel") ? RotationMode.QREL : RotationMode.DQ;
                    }
                }
                if (rotationModeFromScaler == null) {
                    // Older scaler files: assume legacy dq
                    rotationModeFromScaler = RotationMode.DQ;
                }
            }

            // Load ONNX Model
            env = OrtEnvironment.getEnvironment();
            try (InputStream is = getClass().getResourceAsStream(MODEL_PATH)) {
                if (is == null) {
                    logger.severe("Model not found at " + MODEL_PATH);
                    return;
                }
                byte[] modelBytes = is.readAllBytes();
                if (env != null) {
                    session = env.createSession(modelBytes, new OrtSession.SessionOptions());
                }
            }

            isInitialized = true;
            logger.info("TrajectoryPredictor initialized successfully.");

            boolean effectiveRelQuat = REL_QUAT_OVERRIDE.orElse(rotationModeFromScaler == RotationMode.QREL);
            logger.info(String.format(Locale.US,
                    "TrajectoryPredictor config: outputScale=%s, legacyOutputDenorm=%s, relQuat=%s (override=%s, scalerRotationMode=%s), quatSignFix=%s, autoStillMm=%.3f",
                    OUTPUT_SCALE_MODE,
                    LEGACY_OUTPUT_DENORM_FLAG.isPresent() ? LEGACY_OUTPUT_DENORM_FLAG.get().toString() : "<unset>",
                    effectiveRelQuat,
                    REL_QUAT_OVERRIDE.isPresent() ? REL_QUAT_OVERRIDE.get().toString() : "<unset>",
                    rotationModeFromScaler,
                    APPLY_QUATERNION_SIGN_FIX,
                    AUTO_STILL_REF_LEN_MM));

        } catch (Exception e) {
            logger.log(Level.SEVERE, "Failed to initialize TrajectoryPredictor", e);
        }
    }

    private static OutputScaleMode parseOutputScaleMode() {
        String s = System.getProperty("igt.pred.outputScale", "auto");
        if (s == null) return OutputScaleMode.AUTO;
        return switch (s.trim().toLowerCase(Locale.ROOT)) {
            case "raw" -> OutputScaleMode.RAW;
            case "denorm", "denormalize", "denormalized", "true" -> OutputScaleMode.DENORM;
            case "auto" -> OutputScaleMode.AUTO;
            default -> {
                Logger.getLogger(TrajectoryPredictor.class.getName())
                        .warning("Unknown -Digt.pred.outputScale='" + s + "', falling back to 'auto'.");
                yield OutputScaleMode.AUTO;
            }
        };
    }

    private static Optional<Boolean> parseLegacyOutputDenormFlag() {
        // If property is absent, return empty so AUTO/raw/denorm via outputScale can decide.
        String v = System.getProperty("igt.pred.outputDenorm");
        if (v == null) return Optional.empty();
        return Optional.of(Boolean.parseBoolean(v));
    }

    private OutputScaleMode resolveOutputScaleMode(List<Measurement> sequence, float[] flatPredictions) {
        // Legacy property overrides everything for backward compatibility.
        if (LEGACY_OUTPUT_DENORM_FLAG.isPresent()) {
            return LEGACY_OUTPUT_DENORM_FLAG.get() ? OutputScaleMode.DENORM : OutputScaleMode.RAW;
        }

        if (OUTPUT_SCALE_MODE != OutputScaleMode.AUTO) {
            return OUTPUT_SCALE_MODE;
        }

        long now = System.currentTimeMillis();

        // If we already picked a mode and we're throttled, keep it.
        if (autoChosenMode != null && (now - lastAutoEvalMs) < AUTO_REEVAL_THROTTLE_MS) {
            return autoChosenMode;
        }

        double refLen = estimateTypicalMeasuredDeltaLen(sequence);

        // If we're effectively not moving, keep the previous decision (or default once).
        if (Double.isFinite(refLen) && refLen > 0.0 && refLen < AUTO_STILL_REF_LEN_MM) {
            if (autoChosenMode != null) {
                return autoChosenMode;
            }
            // First ever resolution while still: keep legacy behavior.
            autoChosenMode = OutputScaleMode.RAW;
            logger.fine(String.format(Locale.US,
                    "TrajectoryPredictor outputScale=AUTO: refLen=%.6fmm < stillThreshold=%.3fmm, defaulting to RAW.",
                    refLen, AUTO_STILL_REF_LEN_MM));
            lastAutoEvalMs = now;
            return autoChosenMode;
        }

        // Past this point we may actually decide; update the eval timestamp.
        lastAutoEvalMs = now;

        if (!(Double.isFinite(refLen) && refLen > AUTO_MIN_REF_LEN)) {
            // If we can't estimate, default to RAW to preserve legacy behavior.
            if (autoChosenMode == null) {
                autoChosenMode = OutputScaleMode.RAW;
                logger.fine("TrajectoryPredictor outputScale=AUTO: insufficient motion history, defaulting to RAW.");
            }
            return autoChosenMode;
        }

        if (flatPredictions == null || flatPredictions.length < 3) {
            if (autoChosenMode == null) autoChosenMode = OutputScaleMode.RAW;
            return autoChosenMode;
        }

        // Compare first step output magnitude in both interpretations.
        double dxRaw = flatPredictions[0];
        double dyRaw = flatPredictions[1];
        double dzRaw = flatPredictions[2];
        double rawLen = Math.sqrt(dxRaw * dxRaw + dyRaw * dyRaw + dzRaw * dzRaw);

        double dxDen = dxRaw * std[0] + mean[0];
        double dyDen = dyRaw * std[1] + mean[1];
        double dzDen = dzRaw * std[2] + mean[2];
        double denLen = Math.sqrt(dxDen * dxDen + dyDen * dyDen + dzDen * dzDen);

        // Choose the interpretation whose magnitude is closer to measured deltas.
        double rawErr = Math.abs(rawLen - refLen);
        double denErr = Math.abs(denLen - refLen);
        OutputScaleMode chosen = (denErr < rawErr) ? OutputScaleMode.DENORM : OutputScaleMode.RAW;

        if (autoChosenMode != chosen) {
            autoChosenMode = chosen;
            logger.info(String.format(Locale.US,
                    "TrajectoryPredictor outputScale=AUTO resolved to %s (refLen=%.6f, rawLen=%.6f, denormLen=%.6f)",
                    chosen, refLen, rawLen, denLen));
        }

        return autoChosenMode;
    }

    private double estimateTypicalMeasuredDeltaLen(List<Measurement> sequence) {
        if (sequence == null || sequence.size() < 2) return Double.NaN;

        ArrayList<Double> lens = new ArrayList<>();
        // sequence is (SEQUENCE_LENGTH+1) long; use the tail by default.
        for (int i = Math.max(1, sequence.size() - AUTO_DELTA_WINDOW); i < sequence.size(); i++) {
            Measurement prev = sequence.get(i - 1);
            Measurement curr = sequence.get(i);
            if (prev == null || curr == null || prev.getPos() == null || curr.getPos() == null) continue;
            double dx = curr.getPos().getX() - prev.getPos().getX();
            double dy = curr.getPos().getY() - prev.getPos().getY();
            double dz = curr.getPos().getZ() - prev.getPos().getZ();
            double len = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (Double.isFinite(len)) lens.add(len);
        }
        if (lens.isEmpty()) return Double.NaN;
        Collections.sort(lens);
        return lens.get(lens.size() / 2); // median for robustness
    }

    /**
     * Predicts future positions based on the history of measurements.
     * @param history List of at least SEQUENCE_LENGTH measurements. The last one is the most recent.
     * @return List of predicted Vector3D positions, or empty list if prediction fails.
     */
    public List<Vector3D> predict(List<Measurement> history) {
        return predictInternal(history, /*deltasAreToolLocal*/ false);
    }

    /**
     * Variant of {@link #predict(List)} that interprets the model output (dx,dy,dz) as tool-local deltas.
     * It rotates each delta into the measurement/world frame using the latest tool rotation quaternion
     * before integrating positions.
     *
     * Enable via PredictionManager toggle: -Digt.pred.deltaToolLocal=true
     */
    public List<Vector3D> predictWithToolLocalDeltas(List<Measurement> history) {
        // default implementation: run regular predict but with delta rotation at integration time
        return predictInternal(history, /*deltasAreToolLocal*/ true);
    }

    private List<Vector3D> predictInternal(List<Measurement> history, boolean deltasAreToolLocal) {
        if (!isInitialized) {
            logger.warning("TrajectoryPredictor not initialized");
            return Collections.emptyList();
        }
        if (history.size() < SEQUENCE_LENGTH + 1) {
            return Collections.emptyList();
        }

        List<Measurement> sequence = history.subList(history.size() - (SEQUENCE_LENGTH + 1), history.size());

        final boolean useRelativeQuat = REL_QUAT_OVERRIDE.orElse(rotationModeFromScaler == RotationMode.QREL);

        try {
            // Prepare input tensor
            float[] inputData = new float[SEQUENCE_LENGTH * FEATURES];
            for (int i = 0; i < SEQUENCE_LENGTH; i++) {
                Measurement mPrev = sequence.get(i);
                Measurement mCurr = sequence.get(i + 1);

                double dx = mCurr.getPos().getX() - mPrev.getPos().getX();
                double dy = mCurr.getPos().getY() - mPrev.getPos().getY();
                double dz = mCurr.getPos().getZ() - mPrev.getPos().getZ();

                Quaternion qPrev = mPrev.getRotation();
                Quaternion qCurr = mCurr.getRotation();
                if (qPrev == null || qCurr == null) {
                    return Collections.emptyList();
                }

                double qDot = (qPrev.getW() * qCurr.getW()) + (qPrev.getX() * qCurr.getX()) + (qPrev.getY() * qCurr.getY()) + (qPrev.getZ() * qCurr.getZ());
                if (APPLY_QUATERNION_SIGN_FIX && qDot < 0.0) {
                    qCurr = new Quaternion(-qCurr.getW(), -qCurr.getX(), -qCurr.getY(), -qCurr.getZ());
                }

                final double dqx;
                final double dqy;
                final double dqz;
                final double dqw;

                if (useRelativeQuat) {
                    Quaternion qRel = qPrev.conjugate().multiply(qCurr).normalized();
                    if (qRel.getW() < 0.0) {
                        qRel = new Quaternion(-qRel.getW(), -qRel.getX(), -qRel.getY(), -qRel.getZ());
                    }

                    dqx = qRel.getX();
                    dqy = qRel.getY();
                    dqz = qRel.getZ();
                    dqw = qRel.getW();
                } else {
                    dqx = qCurr.getX() - qPrev.getX();
                    dqy = qCurr.getY() - qPrev.getY();
                    dqz = qCurr.getZ() - qPrev.getZ();
                    dqw = qCurr.getW() - qPrev.getW();
                }

                double[] features = new double[]{dx, dy, dz, dqx, dqy, dqz, dqw};
                for (int j = 0; j < FEATURES; j++) {
                    inputData[i * FEATURES + j] = (float) ((features[j] - mean[j]) / std[j]);
                }
            }

            FloatBuffer inputBuffer = FloatBuffer.wrap(inputData);
            long[] shape = new long[]{1, SEQUENCE_LENGTH, FEATURES};

            try (OnnxTensor inputTensor = OnnxTensor.createTensor(env, inputBuffer, shape)) {
                Map<String, OnnxTensor> inputs = Collections.singletonMap(session.getInputNames().iterator().next(), inputTensor);

                try (OrtSession.Result results = session.run(inputs)) {
                    Object rawValue = results.get(0).getValue();

                    float[][] output2d;
                    if (rawValue instanceof float[][][] raw3d) {
                        if (raw3d.length == 0) {
                            logger.warning("ONNX output batch dimension is empty");
                            return Collections.emptyList();
                        }
                        output2d = raw3d[0];
                    } else if (rawValue instanceof float[][] raw2d) {
                        output2d = raw2d;
                    } else {
                        logger.warning("Unexpected ONNX output type: " + (rawValue == null ? "null" : rawValue.getClass().getName()));
                        return Collections.emptyList();
                    }

                    float[] flatPredictions;
                    int availableSteps;
                    if (output2d.length == 0) {
                        logger.warning("ONNX output has no rows");
                        return Collections.emptyList();
                    }

                    if (output2d.length == 1 && output2d[0] != null && output2d[0].length >= FEATURES) {
                        flatPredictions = output2d[0];
                        availableSteps = flatPredictions.length / FEATURES;
                    } else {
                        availableSteps = output2d.length;
                        flatPredictions = new float[availableSteps * FEATURES];
                        for (int i = 0; i < availableSteps; i++) {
                            if (output2d[i] == null || output2d[i].length < FEATURES) {
                                logger.warning("ONNX output row " + i + " has invalid length: " + (output2d[i] == null ? "null" : output2d[i].length));
                                return Collections.emptyList();
                            }
                            System.arraycopy(output2d[i], 0, flatPredictions, i * FEATURES, FEATURES);
                        }
                    }

                    int stepsToUse = Math.min(PREDICTION_STEPS, availableSteps);
                    List<Vector3D> predictedPositions = new ArrayList<>(stepsToUse);

                    OutputScaleMode scaleMode = resolveOutputScaleMode(sequence, flatPredictions);
                    boolean applyOutputDenormalization = (scaleMode == OutputScaleMode.DENORM);

                    Measurement lastMeasurement = sequence.get(SEQUENCE_LENGTH);
                    double currentX = lastMeasurement.getPos().getX();
                    double currentY = lastMeasurement.getPos().getY();
                    double currentZ = lastMeasurement.getPos().getZ();

                    // Rotation to transform tool-local deltas -> measurement/world deltas.
                    // If missing, we just fall back to identity.
                    final Quaternion qToolWorld = lastMeasurement.getRotation();
                    final Matrix3D rToolWorld = (deltasAreToolLocal && qToolWorld != null)
                            ? qToolWorld.toRotationMatrix()
                            : null;

                    // Optional debug: inspect raw + denormalized position deltas
                    if (DEBUG_MODEL_OUTPUT_DELTAS && logger.isLoggable(Level.FINE)) {
                        long now = System.currentTimeMillis();
                        if (now - lastDebugLogMs > DEBUG_LOG_THROTTLE_MS) {
                            lastDebugLogMs = now;
                            int ofs0 = 0;

                            // Raw model outputs
                            double dxRaw = flatPredictions[ofs0];
                            double dyRaw = flatPredictions[ofs0 + 1];
                            double dzRaw = flatPredictions[ofs0 + 2];

                            // Denormalized deltas
                            double dx0 = dxRaw * std[0] + mean[0];
                            double dy0 = dyRaw * std[1] + mean[1];
                            double dz0 = dzRaw * std[2] + mean[2];

                            // Chosen deltas
                            double dxUse = applyOutputDenormalization ? dx0 : dxRaw;
                            double dyUse = applyOutputDenormalization ? dy0 : dyRaw;
                            double dzUse = applyOutputDenormalization ? dz0 : dzRaw;

                            double rawLen = Math.sqrt(dxRaw * dxRaw + dyRaw * dyRaw + dzRaw * dzRaw);
                            double denormLen = Math.sqrt(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                            double useLen = Math.sqrt(dxUse * dxUse + dyUse * dyUse + dzUse * dzUse);

                            logger.fine(String.format(Locale.US,
                                    "Model delta[0] raw=(%.6f, %.6f, %.6f) | rawLen=%.6f | denorm=(%.6f, %.6f, %.6f) | denormLen=%.6f | using=%s | useLen=%.6f",
                                    dxRaw, dyRaw, dzRaw, rawLen,
                                    dx0, dy0, dz0, denormLen,
                                    applyOutputDenormalization ? "denorm" : "raw",
                                    useLen));
                        }
                    }

                    for (int i = 0; i < stepsToUse; i++) {
                        int offset = i * FEATURES;
                        if (offset + 2 >= flatPredictions.length) {
                            break;
                        }

                        double dxRaw = flatPredictions[offset];
                        double dyRaw = flatPredictions[offset + 1];
                        double dzRaw = flatPredictions[offset + 2];

                        double dx;
                        double dy;
                        double dz;
                        if (applyOutputDenormalization) {
                            dx = dxRaw * std[0] + mean[0];
                            dy = dyRaw * std[1] + mean[1];
                            dz = dzRaw * std[2] + mean[2];
                        } else {
                            dx = dxRaw;
                            dy = dyRaw;
                            dz = dzRaw;
                        }

                        if (rToolWorld != null) {
                            // delta_world = R_tool_world * delta_tool
                            double wx = (rToolWorld.get(0, 0) * dx) + (rToolWorld.get(0, 1) * dy) + (rToolWorld.get(0, 2) * dz);
                            double wy = (rToolWorld.get(1, 0) * dx) + (rToolWorld.get(1, 1) * dy) + (rToolWorld.get(1, 2) * dz);
                            double wz = (rToolWorld.get(2, 0) * dx) + (rToolWorld.get(2, 1) * dy) + (rToolWorld.get(2, 2) * dz);
                            dx = wx;
                            dy = wy;
                            dz = wz;
                        }

                        currentX += dx;
                        currentY += dy;
                        currentZ += dz;

                        predictedPositions.add(new Vector3D(currentX, currentY, currentZ));
                    }
                    return predictedPositions;
                }
            }

        } catch (Exception e) {
            logger.log(Level.WARNING, "Prediction failed", e);
            return Collections.emptyList();
        }
    }

    public void close() {
        try {
            if (session != null) session.close();
            if (env != null) env.close();
        } catch (OrtException e) {
            logger.log(Level.SEVERE, "Error closing ONNX session", e);
        }
    }
}
