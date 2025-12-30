package algorithm;

import shapes.STLModel;
import util.Vector3D;
import util.Quaternion;
import shapes.CameraContainer;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.HashMap;
import java.util.logging.Level;
import java.util.logging.Logger;

// PredictionManager handles the prediction and visualization of tool trajectories
public class PredictionManager {
    private static final Logger logger = Logger.getLogger(PredictionManager.class.getName());

    /**
     * Fallback tracking dt (s) used when timestamps cannot be used.
     * Override via: -Digt.tracking.dtS=0.0333
     */
    private static final double FALLBACK_DT_S =
            Double.parseDouble(System.getProperty("igt.tracking.dtS", String.valueOf(TrackingTiming.DEFAULT_DT_S)));

    private static final double TIP_OFFSET_MM = shapes.NeedleProjection.DEFAULT_LEN_MM;

    // Adaptive visualization horizon: aim to show at least this much predicted length.
    private static final boolean ADAPTIVE_VISUAL_HORIZON = true;
    private static final double VISUAL_MIN_PATH_LEN_MM = 20.0;
    private static final double VISUAL_HORIZON_MAX_S = 5.0;

    // Throttled diagnostics to diagnose unit/scale or delta-vs-absolute issues.
    // Enable via: -Digt.pred.diagnostics=true
    private static final boolean DEBUG_PREDICTION_DIAGNOSTICS =
            Boolean.parseBoolean(System.getProperty("igt.pred.diagnostics", "true"));

    private static final long DEBUG_LOG_THROTTLE_MS = 1000;
    private long lastDebugLogMs = 0L;

    private final PredictionVisualizer predictionVisualizer = new PredictionVisualizer();
    private final HistoryVisualizer historyVisualizer = new HistoryVisualizer();

    private boolean predictionEnabled = false;
    private double predictionHorizon = 1.0;

    private final Map<String, Integer> lastMeasurementCountByTool = new HashMap<>();
    private volatile boolean clearedForThisRestart = false;

    // Frame counter for throttling expensive work
    private int frameCounter = 0;

    // Collision throttling (performance safety)
    private static final boolean COLLISION_ENABLED =
            Boolean.parseBoolean(System.getProperty("igt.collision.enabled", "true"));

    // Run collision checks only every N frames (1 = every frame).
    private static final int COLLISION_CHECK_EVERY_N_FRAMES =
            Integer.parseInt(System.getProperty("igt.collision.everyNFrames", "3"));

    // Cap how many points are used for collision checking (independent of render decimation).
    private static final int COLLISION_MAX_PATH_POINTS =
            Integer.parseInt(System.getProperty("igt.collision.maxPathPoints", "20"));

    // Robust NN gating / reject settings (JVM-configurable)

    /** Absolute hard max step (mm) for NN tip polyline. Reject if exceeded. */
    private static final double NN_HARD_MAX_STEP_MM =
            Double.parseDouble(System.getProperty("igt.pred.nnMaxStepMm", "75.0"));

    /** Ratio upper bound: reject if nnStep / max(measStep, eps) exceeds this. */
    private static final double NN_STEP_RATIO_MAX =
            Double.parseDouble(System.getProperty("igt.pred.nnStepRatioMax", "8.0"));

    /** Ratio lower bound: reject if nnStep / measStep is too small while measStep is clearly moving. */
    private static final double NN_STEP_RATIO_MIN =
            Double.parseDouble(System.getProperty("igt.pred.nnStepRatioMin", "0.1"));

    /** Only apply the ratio-min check if measured motion per frame exceeds this (mm). */
    private static final double NN_RATIO_MIN_APPLIES_ABOVE_MEAS_MM =
            Double.parseDouble(System.getProperty("igt.pred.nnRatioMinAppliesAboveMeasMm", "2.0"));

    /** Treat below this measured step as "still" (mm/frame). Defaults to same as predictor autoStillMm. */
    private static final double STILL_STEP_MM =
            Double.parseDouble(System.getProperty("igt.pred.autoStillMm", "0.8"));

    /** If true, clamp suspicious NN steps instead of rejecting/fallback. */
    private static final boolean NN_CLAMP_INSTEAD_OF_REJECT =
            Boolean.parseBoolean(System.getProperty("igt.pred.nnClamp", "true"));

    /** Clamp rule: stepLen <= measStep * factor + mmBias. */
    private static final double NN_CLAMP_FACTOR =
            Double.parseDouble(System.getProperty("igt.pred.nnClampFactor", "5.0"));

    /** Clamp rule bias in mm (still allows some motion even if measStep ~ 0). */
    private static final double NN_CLAMP_BIAS_MM =
            Double.parseDouble(System.getProperty("igt.pred.nnClampBiasMm", "1.0"));

    private static final double EPS_MM = 1e-6;

    // If true, interpret NN output deltas as tool-local and rotate them into measurement/world frame using the latest tool rotation before integrating.
    private static final boolean NN_DELTAS_ARE_TOOL_LOCAL =
            Boolean.parseBoolean(System.getProperty("igt.pred.deltaToolLocal", "true"));

    private static final double NN_OUTPUT_SCALE =
            Double.parseDouble(System.getProperty("igt.pred.nnScale", "2.5"));

    /**
     * If true, auto-scale NN output so its typical per-step magnitude matches measured motion.
     */
    private static final boolean NN_AUTO_SCALE =
            Boolean.parseBoolean(System.getProperty("igt.pred.nnAutoScale", "true"));

    /** Clamp bounds for auto scale. */
    private static final double NN_AUTO_SCALE_MIN =
            Double.parseDouble(System.getProperty("igt.pred.nnAutoScaleMin", "0.5"));
    private static final double NN_AUTO_SCALE_MAX =
            Double.parseDouble(System.getProperty("igt.pred.nnAutoScaleMax", "10.0"));

    /**
     * If NN predicted length is less than this fraction of expectedLen (=speed*horizon), fallback to CV.
     * Enable by keeping this > 0.
     */
    private static final double NN_TOO_SMALL_FRACTION_OF_EXPECTED =
            Double.parseDouble(System.getProperty("igt.pred.nnTooSmallFrac", "0.2"));

    /**
     * If true, resample NN output positions to match maxSteps (horizon/dt) for smoother visuals.
     * Enable/disable via: -Digt.pred.resample=true/false
     */
    private static final boolean RESAMPLE_NN_TO_MAX_STEPS =
            Boolean.parseBoolean(System.getProperty("igt.pred.resample", "false"));

    /**
     * Demo strategy: extend NN path with constant-velocity steps up to maxSteps (horizon/dt).
     * This preserves NN shape for the first few steps while guaranteeing a long horizon.
     * Enable via: -Digt.pred.hybrid=true
     */
    private static final boolean HYBRID_NN_PLUS_CV_FILL =
            Boolean.parseBoolean(System.getProperty("igt.pred.hybrid", "false"));

    /** Only fill if NN has at least this many points (needs 2 to estimate velocity). */
    private static final int HYBRID_MIN_NN_POINTS =
            Integer.parseInt(System.getProperty("igt.pred.hybridMinPoints", "2"));

    /**
     * Extend an absolute-position path with constant-velocity steps (index-space velocity) until size==desiredSteps.
     * Uses last two points to estimate per-step displacement.
     */
    private static List<Vector3D> extendWithConstantVelocity(List<Vector3D> pts, int desiredSteps) {
        if (pts == null) return null;
        if (desiredSteps <= 0) return pts;
        if (pts.size() >= desiredSteps) return pts;
        if (pts.size() < 2) return pts;

        ArrayList<Vector3D> out = new ArrayList<>(desiredSteps);
        out.addAll(pts);

        Vector3D prev = out.get(out.size() - 2);
        Vector3D last = out.get(out.size() - 1);
        if (prev == null || last == null) return out;

        // per-step displacement
        double vx = last.getX() - prev.getX();
        double vy = last.getY() - prev.getY();
        double vz = last.getZ() - prev.getZ();

        // Avoid creating NaNs
        if (!Double.isFinite(vx) || !Double.isFinite(vy) || !Double.isFinite(vz)) return out;

        while (out.size() < desiredSteps) {
            last = out.get(out.size() - 1);
            if (last == null) break;
            out.add(new Vector3D(last.getX() + vx, last.getY() + vy, last.getZ() + vz));
        }
        return out;
    }

    /**
     * Resample by linear interpolation in index-space:
     * - input m points (typically 5)
     * - output n points (typically 30)
     */
    private static List<Vector3D> resampleByIndexLinear(List<Vector3D> pts, int n) {
        if (pts == null || pts.isEmpty() || n <= 0) return java.util.Collections.emptyList();
        int m = pts.size();
        if (m == 1) {
            return new java.util.ArrayList<>(java.util.Collections.nCopies(n, pts.get(0)));
        }
        if (n == m) return pts;

        ArrayList<Vector3D> out = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            double t = (double) i * (m - 1) / (double) (n - 1); // 0..m-1
            int i0 = (int) Math.floor(t);
            int i1 = Math.min(i0 + 1, m - 1);
            double a = t - i0;
            Vector3D p0 = pts.get(i0);
            Vector3D p1 = pts.get(i1);
            if (p0 == null || p1 == null) {
                out.add(p0 != null ? p0 : p1);
                continue;
            }
            out.add(new Vector3D(
                    p0.getX() + a * (p1.getX() - p0.getX()),
                    p0.getY() + a * (p1.getY() - p0.getY()),
                    p0.getZ() + a * (p1.getZ() - p0.getZ())
            ));
        }
        return out;
    }

    public PredictionManager() {
    }

    public PredictionVisualizer getPredictionVisualizer() {
        return predictionVisualizer;
    }

    public HistoryVisualizer getHistoryVisualizer() {
        return historyVisualizer;
    }

    public void setPredictionEnabled(boolean enabled) {
        this.predictionEnabled = enabled;
        if (!enabled) {
            historyVisualizer.clear();
            predictionVisualizer.clear();
        }
    }

    public boolean isPredictionEnabled() {
        return predictionEnabled;
    }

    public void setPredictionHorizon(double horizon) {
        this.predictionHorizon = Math.max(0.1, horizon);
    }

    public void clear() {
        historyVisualizer.clear();
        predictionVisualizer.clear();
        lastMeasurementCountByTool.clear();
        clearedForThisRestart = false;
    }

    // Main update method to be called each frame
    public void update(List<Tool> tools, CollisionManager collisionManager, ArrayList<STLModel> stlModels) {
        if (!predictionEnabled) return;

        boolean detectedRestartThisFrame = false;

        for (Tool tool : tools) {
            List<Measurement> measurements = tool.getMeasurement();
            int mCount = (measurements == null) ? 0 : measurements.size();

            Integer prev = lastMeasurementCountByTool.put(tool.getName(), mCount);
            if (prev != null && mCount < prev) {
                detectedRestartThisFrame = true;
            }
        }

        // If the data source looped/restarted, clear trails once
        if (detectedRestartThisFrame && !clearedForThisRestart) {
            clearedForThisRestart = true;
            javafx.application.Platform.runLater(() -> {
                historyVisualizer.clear();
                predictionVisualizer.clear();
            });
        }
        if (!detectedRestartThisFrame) {
            clearedForThisRestart = false;
        }

        for (Tool tool : tools) {
            List<Measurement> measurements = tool.getMeasurement();

            // Derive dt from timestamps for this tool
            final double dtS = TrackingTiming.estimateDtSeconds(measurements, FALLBACK_DT_S);
            if (collisionManager != null) {
                collisionManager.setEstimatedDtSeconds(dtS);
            }

            // Ghost/History trail
            List<Vector3D> historyPath = historyVisualizer.buildHistoryPath(tool, measurements);
            historyVisualizer.renderGhostHistory(tool.getName(), historyPath);

            // Compute measured tip speed (mm/s) for adaptive horizon and CV fallback.
            double measuredTipSpeedMmPerS = estimateMeasuredTipSpeedMmPerS(tool, measurements, dtS);

            double visualHorizonS = predictionHorizon;
            if (ADAPTIVE_VISUAL_HORIZON && Double.isFinite(measuredTipSpeedMmPerS) && measuredTipSpeedMmPerS > 1e-6) {
                double horizonNeeded = VISUAL_MIN_PATH_LEN_MM / measuredTipSpeedMmPerS;
                visualHorizonS = Math.min(VISUAL_HORIZON_MAX_S, Math.max(predictionHorizon, horizonNeeded));
            }

            // Prediction
            List<Vector3D> predictedPath;
            if (NN_DELTAS_ARE_TOOL_LOCAL) {
                predictedPath = TrajectoryPredictor.getInstance().predictWithToolLocalDeltas(measurements);
            } else {
                predictedPath = TrajectoryPredictor.getInstance().predict(measurements);
            }

            // Apply optional demo scaling to the NN output path in measurement/world coord.
            predictedPath = applyNnScale(tool, measurements, predictedPath);

            // Build desired step count for the visualization horizon.
            int maxSteps = Math.max(1, (int) Math.round(visualHorizonS / dtS));

            // Hybrid demo strategy: NN shape first, then CV fill to reach horizon.
            if (HYBRID_NN_PLUS_CV_FILL && predictedPath != null && predictedPath.size() >= HYBRID_MIN_NN_POINTS && predictedPath.size() < maxSteps) {
                predictedPath = extendWithConstantVelocity(predictedPath, maxSteps);
            }

            // If NN returns only a few steps (e.g., 5) but horizon/dt expects ~30,
            // resample the absolute positions so the trajectory is smooth and dense.
            if (RESAMPLE_NN_TO_MAX_STEPS && predictedPath != null && predictedPath.size() >= 2 && predictedPath.size() < maxSteps) {
                predictedPath = resampleByIndexLinear(predictedPath, maxSteps);
            }

            // Build NN-based prediction path in real/world tip space
            List<Vector3D> nnPredictionTipPathReal = new ArrayList<>();

            Vector3D tipNow = tool.getNeedleTipPos(TIP_OFFSET_MM);
            if (tipNow != null) {
                nnPredictionTipPathReal.add(tipNow);
            }

            for (int i = 0; predictedPath != null && i < predictedPath.size() && i < maxSteps; i++) {
                Vector3D p = tool.transformPoint(predictedPath.get(i));
                Vector3D dir = tool.getNeedleDirection();
                if (dir != null) {
                    Vector3D d = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
                    d.setMag(TIP_OFFSET_MM);
                    p.addLocal(d);
                }
                nnPredictionTipPathReal.add(p);
            }

            final double nnLenMm = polylineLengthMm(nnPredictionTipPathReal);
            final boolean usedFallback = shouldFallbackToConstantVelocity(tool, measurements, nnPredictionTipPathReal, visualHorizonS, dtS);

            // Final path used for visualization + collision
            List<Vector3D> predictionPathReal = usedFallback
                    ? buildConstantVelocityPredictionTipPath(tool, measurements, visualHorizonS, dtS)
                    : nnPredictionTipPathReal;

            // Baseline for diagnostics: always compute from measurements (independent of NN/fallback).
            // This helps detect frame/rotation issues: if baseline looks sane but NN arcs upwards,
            // NN path is likely in the wrong frame or mis-scaled.
            List<Vector3D> baselinePathReal = buildConstantVelocityPredictionTipPath(tool, measurements, visualHorizonS, dtS);

            // Render decimation (visual-only)
            // Keep full path for collision/math, but render a capped number of points to avoid
            // creating too many 3D Nodes per frame (JavaFX scene graph killer).
            List<Vector3D> predictionPathRealVis = decimateUniformKeepEnds(predictionPathReal, VIS_MAX_POINTS);
            List<Vector3D> baselinePathRealVis = decimateUniformKeepEnds(baselinePathReal, Math.max(0, VIS_MAX_POINTS / 2));

            if (DEBUG_PREDICTION_DIAGNOSTICS) {
                long now = System.currentTimeMillis();
                if (now - lastDebugLogMs > DEBUG_LOG_THROTTLE_MS) {
                    lastDebugLogMs = now;
                    debugPredictionDiagnostics(tool, measurements, predictionPathReal, usedFallback, nnLenMm);
                    debugPredictionFrame(tool, measurements, predictedPath);
                }
            }

            predictionVisualizer.renderPredictionPath(predictionPathRealVis, null, baselinePathRealVis, dtS);

            // Collisions should stay on the configured horizon, not the (possibly extended) visual horizon.
            // IMPORTANT: collision checks are expensive (mesh distance per path point). Throttle + cap points.
            frameCounter++;
            if (collisionManager != null && COLLISION_ENABLED) {
                int n = Math.max(1, COLLISION_CHECK_EVERY_N_FRAMES);
                if ((frameCounter % n) == 0) {
                    List<Vector3D> collisionPathReal = buildTipPathForCollision(tool, predictedPath, dtS);
                    collisionPathReal = decimateUniformKeepEnds(collisionPathReal, COLLISION_MAX_PATH_POINTS);
                    collisionManager.checkCollisions(tool.getName(), collisionPathReal, stlModels);
                }
            }
        }
    }

    /**
     * Cap the number of points rendered for prediction/baseline polylines.
     * This avoids JavaFX UI freezes due to creating hundreds/thousands of 3D nodes per frame.
     * Set to e.g. 60 for demo. Disable by setting <= 0.
     */
    private static final int VIS_MAX_POINTS =
            Integer.parseInt(System.getProperty("igt.pred.visMaxPoints", "30"));

    /** Simple uniform decimation: keep first/last and every k-th point. */
    private static List<Vector3D> decimateUniformKeepEnds(List<Vector3D> pts, int maxPoints) {
        if (pts == null) return null;
        if (maxPoints <= 0) return pts;
        int n = pts.size();
        if (n <= maxPoints) return pts;
        if (maxPoints == 1) return java.util.List.of(pts.get(0));

        int stride = (int) Math.ceil((double) (n - 1) / (double) (maxPoints - 1));
        stride = Math.max(1, stride);
        ArrayList<Vector3D> out = new ArrayList<>(maxPoints);

        // Always keep the first point
        out.add(pts.get(0));
        for (int i = stride; i < n - 1; i += stride) {
            out.add(pts.get(i));
            if (out.size() >= maxPoints - 1) break;
        }
        // Always keep the last point
        out.add(pts.get(n - 1));
        return out;
    }

    private List<Vector3D> applyNnScale(Tool tool, List<Measurement> measurements, List<Vector3D> predictedPathMeas) {
        if (predictedPathMeas == null || predictedPathMeas.isEmpty()) return predictedPathMeas;
        if (tool == null || measurements == null || measurements.isEmpty()) return predictedPathMeas;

        Measurement last = measurements.get(measurements.size() - 1);
        Vector3D now = last.getPos();
        if (now == null) return predictedPathMeas;

        // Estimate typical measured per-frame step (mm) in MEAS frame (position deltas).
        double measStep = Double.NaN;
        if (measurements.size() >= 2) {
            Measurement prev = measurements.get(measurements.size() - 2);
            if (prev != null && prev.getPos() != null) {
                measStep = prev.getPos().distTo(now);
            }
        }

        // NN first-step length (mm) in the same frame.
        Vector3D p0 = predictedPathMeas.get(0);
        double nnStep = (p0 == null) ? Double.NaN : p0.distTo(now);

        double scale = NN_OUTPUT_SCALE;
        if (NN_AUTO_SCALE && Double.isFinite(measStep) && measStep > 1e-6 && Double.isFinite(nnStep) && nnStep > 1e-9) {
            double auto = measStep / nnStep;
            // clamp
            auto = Math.max(NN_AUTO_SCALE_MIN, Math.min(NN_AUTO_SCALE_MAX, auto));
            scale *= auto;
        }

        if (!Double.isFinite(scale) || Math.abs(scale - 1.0) < 1e-9) {
            return predictedPathMeas;
        }

        ArrayList<Vector3D> out = new ArrayList<>(predictedPathMeas.size());
        for (Vector3D p : predictedPathMeas) {
            if (p == null) {
                out.add(null);
                continue;
            }
            double dx = p.getX() - now.getX();
            double dy = p.getY() - now.getY();
            double dz = p.getZ() - now.getZ();
            out.add(new Vector3D(now.getX() + dx * scale, now.getY() + dy * scale, now.getZ() + dz * scale));
        }
        return out;
    }

    private boolean shouldFallbackToConstantVelocity(Tool tool, List<Measurement> measurements, List<Vector3D> predictionTipPathReal) {
        // Accept a single-point prediction (tip + one predicted end-point) as valid.
        if (predictionTipPathReal == null || predictionTipPathReal.isEmpty()) {
            if (DEBUG_PREDICTION_DIAGNOSTICS) {
                logger.log(Level.INFO, "[PredictionDiagnostics] NN rejected: too few prediction points (" +
                        (predictionTipPathReal == null ? "null" : predictionTipPathReal.size()) + ")");
            }
            return true;
        }
        if (predictionTipPathReal.size() == 1) {
            // Still render it (Visualizer will draw a tip->end line). Only fall back if we can't do CV anyway.
            return false;
        }
        // Legacy: need at least 2 points for full polyline checks.
        if (predictionTipPathReal.size() < 2) {
            if (DEBUG_PREDICTION_DIAGNOSTICS) {
                logger.log(Level.INFO, "[PredictionDiagnostics] NN rejected: too few prediction points (" +
                        (predictionTipPathReal == null ? "null" : predictionTipPathReal.size()) + ")");
            }
            return true;
        }
        if (measurements == null || measurements.size() < 2) return false; // can't build CV reliably

        // Measured step (mm/frame)
        double measTipStep = estimateMeasuredTipStepMm(tool, measurements);

        // Hard reject: NaN/Inf in NN path or extreme jump
        double maxNnStep = 0.0;
        for (int i = 0; i < predictionTipPathReal.size(); i++) {
            Vector3D p = predictionTipPathReal.get(i);
            if (!isFiniteVec(p)) {
                if (DEBUG_PREDICTION_DIAGNOSTICS) {
                    logger.log(Level.INFO, "[PredictionDiagnostics] NN rejected: NaN/Inf in predicted tip path");
                }
                return true;
            }
            if (i > 0) {
                Vector3D prev = predictionTipPathReal.get(i - 1);
                if (prev != null) {
                    double step = prev.distTo(p);
                    if (!Double.isFinite(step)) {
                        if (DEBUG_PREDICTION_DIAGNOSTICS) {
                            logger.log(Level.INFO, "[PredictionDiagnostics] NN rejected: NaN/Inf step length");
                        }
                        return true;
                    }
                    maxNnStep = Math.max(maxNnStep, step);
                    if (step > NN_HARD_MAX_STEP_MM) {
                        if (DEBUG_PREDICTION_DIAGNOSTICS) {
                            logger.log(Level.INFO, String.format(java.util.Locale.US,
                                    "[PredictionDiagnostics] NN rejected: stepMm=%.2f exceeds nnMaxStepMm=%.2f",
                                    step, NN_HARD_MAX_STEP_MM));
                        }
                        return true;
                    }
                }
            }
        }

        // Soft gating: treat "too small" as potentially still. Do not reject just because it is small.
        // Relative outlier check vs measured motion.
        double denom = Math.max(EPS_MM, Double.isFinite(measTipStep) ? measTipStep : 0.0);
        double ratio = maxNnStep / denom;

        // If we're basically still, accept NN (it being "still" is fine).
        if (Double.isFinite(measTipStep) && measTipStep < STILL_STEP_MM) {
            return false;
        }

        // Upper outlier: NN too large compared to motion
        if (Double.isFinite(measTipStep) && ratio > NN_STEP_RATIO_MAX) {
            if (NN_CLAMP_INSTEAD_OF_REJECT) {
                clampTipPathStepsInPlace(predictionTipPathReal, measTipStep);
                if (DEBUG_PREDICTION_DIAGNOSTICS) {
                    logger.log(Level.INFO, String.format(java.util.Locale.US,
                            "[PredictionDiagnostics] NN clamped: maxNnStep=%.2f, measTipStep=%.3f, ratio=%.2f > %.2f",
                            maxNnStep, measTipStep, ratio, NN_STEP_RATIO_MAX));
                }
                return false;
            }

            if (DEBUG_PREDICTION_DIAGNOSTICS) {
                logger.log(Level.INFO, String.format(java.util.Locale.US,
                        "[PredictionDiagnostics] NN rejected: maxNnStep=%.2f, measTipStep=%.3f, ratio=%.2f > %.2f (fallback)",
                        maxNnStep, measTipStep, ratio, NN_STEP_RATIO_MAX));
            }
            return true;
        }

        // Lower outlier: NN too small while we clearly move.
        if (Double.isFinite(measTipStep) && measTipStep > NN_RATIO_MIN_APPLIES_ABOVE_MEAS_MM && ratio < NN_STEP_RATIO_MIN) {
            if (DEBUG_PREDICTION_DIAGNOSTICS) {
                logger.log(Level.INFO, String.format(java.util.Locale.US,
                        "[PredictionDiagnostics] NN rejected: maxNnStep=%.2f, measTipStep=%.3f, ratio=%.2f < %.2f while meas>%.2f (fallback)",
                        maxNnStep, measTipStep, ratio, NN_STEP_RATIO_MIN, NN_RATIO_MIN_APPLIES_ABOVE_MEAS_MM));
            }
            return true;
        }

        return false;
    }

    private boolean shouldFallbackToConstantVelocity(Tool tool, List<Measurement> measurements, List<Vector3D> predictionTipPathReal,
                                                    double horizonS, double dtS) {
        boolean baseDecision = shouldFallbackToConstantVelocity(tool, measurements, predictionTipPathReal);
        if (baseDecision) return true;

        // A single predicted end-point is a valid "end in horizon" case.
        if (predictionTipPathReal != null && predictionTipPathReal.size() == 1) {
            return false;
        }

        if (predictionTipPathReal == null || predictionTipPathReal.size() < 2) return true;

        // Expected length from measured speed
        double speed = estimateMeasuredTipSpeedMmPerS(tool, measurements, dtS);
        if (!Double.isFinite(speed) || speed <= 1e-6) return false;

        // IMPORTANT: compare NN length against the effective NN horizon, not the UI horizon.
        // If the NN yields only a few steps, using UI horizon (e.g. 1s) can falsely reject it.
        double effectiveHorizonS = horizonS;
        if (dtS > 1e-9) {
            double nnHorizonS = (predictionTipPathReal.size() - 1) * dtS;
            // Cap to UI horizon in case of resampling or longer-than-requested paths.
            effectiveHorizonS = Math.min(horizonS, nnHorizonS);
        }

        double expectedLen = speed * effectiveHorizonS;
        double nnLen = polylineLengthMm(predictionTipPathReal);

        if (NN_TOO_SMALL_FRACTION_OF_EXPECTED > 0 && Double.isFinite(expectedLen) && expectedLen > 1e-3) {
            if (nnLen < (NN_TOO_SMALL_FRACTION_OF_EXPECTED * expectedLen)) {
                if (DEBUG_PREDICTION_DIAGNOSTICS) {
                    logger.log(Level.INFO, String.format(java.util.Locale.US,
                            "[PredictionDiagnostics] NN rejected: nnLenMm=%.2f < %.2f * expectedLenMm=%.2f (effHorizonS=%.3f, fallback CV)",
                            nnLen, NN_TOO_SMALL_FRACTION_OF_EXPECTED, expectedLen, effectiveHorizonS));
                }
                return true;
            }
        }

        return false;
    }

    private static boolean isFiniteVec(Vector3D v) {
        return v != null && Double.isFinite(v.getX()) && Double.isFinite(v.getY()) && Double.isFinite(v.getZ());
    }

    private double polylineLengthMm(List<Vector3D> pts) {
        if (pts == null || pts.size() < 2) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < pts.size() - 1; i++) {
            Vector3D a = pts.get(i);
            Vector3D b = pts.get(i + 1);
            if (a == null || b == null) continue;
            double d = a.distTo(b);
            if (Double.isFinite(d) && d > 0) sum += d;
        }
        return sum;
    }

    private List<Vector3D> buildConstantVelocityPredictionTipPath(Tool tool, List<Measurement> measurements, double horizonSeconds, double dtS) {
        ArrayList<Vector3D> out = new ArrayList<>();
        if (tool == null || measurements == null || measurements.size() < 2) return out;

        Vector3D tipNow = tool.getNeedleTipPos(TIP_OFFSET_MM);
        if (tipNow == null) return out;
        out.add(tipNow);

        // Approx previous tip position using previous measurement position + current direction.
        Measurement prevMeas = measurements.get(measurements.size() - 2);
        Vector3D prevPos = tool.transformPoint(prevMeas.getPos());
        Vector3D dir = tool.getNeedleDirection();
        if (prevPos == null || dir == null || dir.getMag() < 1e-6) return out;

        Vector3D d = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
        d.setMag(TIP_OFFSET_MM);
        Vector3D tipPrev = new Vector3D(prevPos.getX() + d.getX(), prevPos.getY() + d.getY(), prevPos.getZ() + d.getZ());

        double dt = Math.max(1e-6, dtS);
        Vector3D v = new Vector3D((tipNow.getX() - tipPrev.getX()) / dt,
                (tipNow.getY() - tipPrev.getY()) / dt,
                (tipNow.getZ() - tipPrev.getZ()) / dt);

        int steps = Math.max(1, (int) Math.round(horizonSeconds / dt));
        for (int i = 1; i <= steps; i++) {
            double t = i * dt;
            out.add(new Vector3D(tipNow.getX() + v.getX() * t,
                    tipNow.getY() + v.getY() * t,
                    tipNow.getZ() + v.getZ() * t));
        }

        return out;
    }

    private void debugPredictionDiagnostics(Tool tool, List<Measurement> measurements, List<Vector3D> predictionPathReal, boolean usedFallback, double nnLenMm) {
        if (tool == null) return;

        double predPathLen = polylineLengthMm(predictionPathReal);
        double predMaxStep = 0.0;
        if (predictionPathReal != null) {
            for (int i = 0; i < predictionPathReal.size() - 1; i++) {
                Vector3D a = predictionPathReal.get(i);
                Vector3D b = predictionPathReal.get(i + 1);
                if (a == null || b == null) continue;
                double d = a.distTo(b);
                if (Double.isFinite(d)) predMaxStep = Math.max(predMaxStep, d);
            }
        }

        double measTipStep = Double.NaN;
        if (measurements != null && measurements.size() >= 2) {
            Vector3D tipNow = tool.getNeedleTipPos(TIP_OFFSET_MM);
            Measurement prevMeas = measurements.get(measurements.size() - 2);
            Vector3D prevPos = tool.transformPoint(prevMeas.getPos());
            Vector3D dir = tool.getNeedleDirection();
            if (tipNow != null && prevPos != null && dir != null && dir.getMag() > 1e-6) {
                Vector3D d = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
                d.setMag(TIP_OFFSET_MM);
                Vector3D tipPrev = new Vector3D(prevPos.getX() + d.getX(), prevPos.getY() + d.getY(), prevPos.getZ() + d.getZ());
                measTipStep = tipPrev.distTo(tipNow);
            }
        }

        String msg =
                "[PredictionDiagnostics] tool=" + tool.getName() +
                        " horizonS=" + predictionHorizon +
                        " predLenMm=" + String.format(java.util.Locale.US, "%.2f", predPathLen) +
                        " predMaxStepMm=" + String.format(java.util.Locale.US, "%.3f", predMaxStep) +
                        " measTipStepMm=" + (Double.isFinite(measTipStep)
                        ? String.format(java.util.Locale.US, "%.3f", measTipStep)
                        : "NaN") +
                        " nnLenMm=" + String.format(java.util.Locale.US, "%.2f", nnLenMm) +
                        " usedFallback=" + usedFallback;

        // Use logger so users can control verbosity via logging config.
        logger.log(Level.INFO, msg);
    }

    private double estimateMeasuredTipStepMm(Tool tool, List<Measurement> measurements) {
        return estimateMeasuredTipStepMm(tool, measurements, TrackingTiming.estimateDtSeconds(measurements, FALLBACK_DT_S));
    }

    private double estimateMeasuredTipStepMm(Tool tool, List<Measurement> measurements, double dtS) {
        if (tool == null || measurements == null || measurements.size() < 2) return Double.NaN;

        Vector3D tipNow = tool.getNeedleTipPos(TIP_OFFSET_MM);
        Measurement prevMeas = measurements.get(measurements.size() - 2);
        Vector3D prevPos = tool.transformPoint(prevMeas.getPos());
        Vector3D dir = tool.getNeedleDirection();
        if (tipNow == null || prevPos == null || dir == null || dir.getMag() < 1e-6) return Double.NaN;

        Vector3D d = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
        d.setMag(TIP_OFFSET_MM);
        Vector3D tipPrev = new Vector3D(prevPos.getX() + d.getX(), prevPos.getY() + d.getY(), prevPos.getZ() + d.getZ());

        double stepMm = tipPrev.distTo(tipNow);
        return Double.isFinite(stepMm) ? stepMm : Double.NaN;
    }

    private double estimateMeasuredTipSpeedMmPerS(Tool tool, List<Measurement> measurements) {
        return estimateMeasuredTipSpeedMmPerS(tool, measurements, TrackingTiming.estimateDtSeconds(measurements, FALLBACK_DT_S));
    }

    private double estimateMeasuredTipSpeedMmPerS(Tool tool, List<Measurement> measurements, double dtS) {
        if (tool == null || measurements == null || measurements.size() < 2) return Double.NaN;

        double stepMm = estimateMeasuredTipStepMm(tool, measurements, dtS);
        double dt = Math.max(1e-6, dtS);
        return (Double.isFinite(stepMm) && stepMm >= 0) ? (stepMm / dt) : Double.NaN;
    }

    private List<Vector3D> buildTipPathForCollision(Tool tool, List<Vector3D> predictedPath, double dtS) {
        ArrayList<Vector3D> out = new ArrayList<>();
        Vector3D tipNow = tool.getNeedleTipPos(TIP_OFFSET_MM);
        if (tipNow != null) out.add(tipNow);

        double dt = Math.max(1e-6, dtS);
        int maxSteps = Math.max(1, (int) Math.round(predictionHorizon / dt));
        for (int i = 0; predictedPath != null && i < predictedPath.size() && i < maxSteps; i++) {
            Vector3D p = tool.transformPoint(predictedPath.get(i));
            Vector3D dir = tool.getNeedleDirection();
            if (dir != null) {
                Vector3D d = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
                d.setMag(TIP_OFFSET_MM);
                p.addLocal(d);
            }
            out.add(p);
        }
        return out;
    }

    // Set the camera container for visualization purposes
    public void setCameraContainer(CameraContainer cameraContainer) {
        predictionVisualizer.setCameraContainer(cameraContainer);
    }

    /**
     * Clamp predicted tip polyline step lengths in-place to avoid huge spikes.
     * Keeps the first point intact and limits each subsequent point movement.
     */
    private void clampTipPathStepsInPlace(List<Vector3D> tipPath, double measTipStepMm) {
        if (tipPath == null || tipPath.size() < 2) return;
        if (!Double.isFinite(measTipStepMm)) return;

        double maxStep = (measTipStepMm * NN_CLAMP_FACTOR) + NN_CLAMP_BIAS_MM;
        maxStep = Math.max(0.0, maxStep);

        for (int i = 1; i < tipPath.size(); i++) {
            Vector3D prev = tipPath.get(i - 1);
            Vector3D curr = tipPath.get(i);
            if (prev == null || curr == null) continue;

            double dx = curr.getX() - prev.getX();
            double dy = curr.getY() - prev.getY();
            double dz = curr.getZ() - prev.getZ();
            double len = Math.sqrt(dx * dx + dy * dy + dz * dz);
            if (!Double.isFinite(len) || len <= maxStep || len < 1e-12) continue;

            double s = maxStep / len;
            tipPath.set(i, new Vector3D(prev.getX() + dx * s, prev.getY() + dy * s, prev.getZ() + dz * s));
        }
    }

    /**
     * Quick frame check:
     * - logs the delta between current measured position and first predicted position (in measurement frame)
     * - logs tool rotation (quaternion)
     * If Y dominates while tool is moving forward, you're likely applying tool-local deltas as world deltas.
     */
    private void debugPredictionFrame(Tool tool, List<Measurement> measurements, List<Vector3D> predictedPathMeas) {
        try {
            if (measurements == null || measurements.size() < 2) return;
            if (predictedPathMeas == null || predictedPathMeas.isEmpty()) return;

            Measurement last = measurements.get(measurements.size() - 1);
            Vector3D now = last.getPos();
            Vector3D p0 = predictedPathMeas.get(0);
            if (now == null || p0 == null) return;

            double dx = p0.getX() - now.getX();
            double dy = p0.getY() - now.getY();
            double dz = p0.getZ() - now.getZ();

            Quaternion q = last.getRotation();
            String qStr = (q == null)
                    ? "null"
                    : String.format(java.util.Locale.US, "(w=%.4f,x=%.4f,y=%.4f,z=%.4f)", q.getW(), q.getX(), q.getY(), q.getZ());

            logger.info(String.format(java.util.Locale.US,
                    "[PredFrame] tool=%s mode=%s dMeas(p0-now)=(%.3f, %.3f, %.3f) | |d|=%.3f | quat=%s",
                    tool == null ? "?" : tool.getName(),
                    NN_DELTAS_ARE_TOOL_LOCAL ? "toolLocal->world" : "world/meas",
                    dx, dy, dz,
                    Math.sqrt(dx * dx + dy * dy + dz * dz),
                    qStr));
        } catch (Exception ignore) {
            // diagnostics must never break rendering
        }
    }
}
