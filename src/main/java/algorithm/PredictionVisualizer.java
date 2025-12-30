package algorithm;

import javafx.scene.Group;
import javafx.scene.paint.Color;
import javafx.scene.paint.PhongMaterial;
import javafx.scene.shape.Cylinder;
import javafx.scene.shape.Sphere;
import javafx.scene.shape.Box;
import javafx.scene.DepthTest;
import javafx.geometry.Point3D;
import javafx.scene.Camera;
import shapes.CameraContainer;
import util.Vector3D;
import java.util.ArrayList;
import java.util.List;
import java.util.LinkedList;
import java.util.Deque;
import javafx.scene.transform.Rotate;

/**
 * Helper class for visualizing trajectory prediction and uncertainty.
 * Extracted from VisualizationManager.
 */
public class PredictionVisualizer {

    // Prediction visualization tuning
    private static final double PREDICTION_LINE_RADIUS = 2.8;
    /** Radius (mm) for the orange prediction polyline cylinders. */
    private static final double PREDICTION_PATH_RADIUS_MM =
            Double.parseDouble(System.getProperty("igt.pred.pathRadiusMm", String.valueOf(PREDICTION_LINE_RADIUS)));
    private static final double PREDICTION_DASH_LEN_MM = 3.0;
    private static final double PREDICTION_DASH_GAP_MM = 2.5;
    private static final double PREDICTION_MIN_SEGMENT_MM = 0.2;
    private static final double PREDICTION_SOLID_IF_SHORT_MM = 10.0;
    private static final int PREDICTION_MARKER_COUNT = 6;
    private static final double PREDICTION_ARROW_STUB_LEN_MM = 12.0;
    private static final double PREDICTION_ARROW_STUB_RADIUS_MM = 2.6;
    private static final double PREDICTION_VISUAL_OFFSET_MM = 0.0; // e.g. 10.0 side offset so path is visible next to needle
    private static final double PREDICTION_END_MARKER_SCALE = 0.9; // reduce end ball dominance
    private static final double PREDICTION_GHOST_NEEDLE_LEN_MM = 35.0;
    private static final double PREDICTION_GHOST_NEEDLE_THICKNESS_MM = 1.2;

    // If the predicted path is very short, it becomes invisible at scene scale.
    // This is a render-only clamp (does not change prediction/collision).
    private static final double PREDICTION_MIN_VISIBLE_TOTAL_MM = 25.0;

    private final Group predictionPathGroup = new Group();
    private final Group historyGhostGroup = new Group();
    private final Group futureGhostGroup = new Group();
    // Holds any line/arc/dash prediction visuals (legacy). We clear this every frame.
    private final Group legacyPredictionGroup = new Group();

    // Internal history buffer so ghost bubbles work even if the caller doesn't explicitly provide history.
    private static final int HISTORY_MAX_POINTS = 14;
    private final Deque<Vector3D> internalTipHistory = new LinkedList<>();

    /**
     * Direction stabilization for visualization (does NOT change prediction/collision).
     *
     * Modes:
     *  - off: current behavior (use prediction direction as-is)
     *  - soft: blend prediction direction towards stable measured motion direction
     *  - hard: overwrite prediction direction with stable measured motion direction
     */
    private enum DirectionStabilizationMode {
        OFF, SOFT, HARD
    }

    private static DirectionStabilizationMode parseDirectionStabilizationMode(String raw) {
        if (raw == null) return DirectionStabilizationMode.OFF;
        String s = raw.trim().toLowerCase();
        return switch (s) {
            case "soft" -> DirectionStabilizationMode.SOFT;
            case "hard" -> DirectionStabilizationMode.HARD;
            default -> DirectionStabilizationMode.OFF;
        };
    }

    // Use system property only as DEFAULT; allow runtime override via UI.
    private volatile DirectionStabilizationMode directionStabilizationMode =
            parseDirectionStabilizationMode(System.getProperty("igt.pred.stabilizeDirection", "off"));

    public void setDirectionStabilizationMode(String mode) {
        this.directionStabilizationMode = parseDirectionStabilizationMode(mode);
    }

    public void setDirectionStabilizationModeOff() {
        this.directionStabilizationMode = DirectionStabilizationMode.OFF;
    }

    public void setDirectionStabilizationModeSoft() {
        this.directionStabilizationMode = DirectionStabilizationMode.SOFT;
    }

    public void setDirectionStabilizationModeHard() {
        this.directionStabilizationMode = DirectionStabilizationMode.HARD;
    }

    public String getDirectionStabilizationMode() {
        return switch (directionStabilizationMode) {
            case SOFT -> "soft";
            case HARD -> "hard";
            default -> "off";
        };
    }

    // Last stable direction for the ghost needle (used when NN displacement is extremely small).
    private Vector3D lastGhostDir = new Vector3D(1, 0, 0);

    /** Last stabilized direction (unit-ish). */
    private Vector3D lastStabilizedDir = new Vector3D(1, 0, 0);

    {
        // Keep prediction & ghost overlays visible even if they lie inside a mesh.
        predictionPathGroup.setDepthTest(DepthTest.DISABLE);
        historyGhostGroup.setDepthTest(DepthTest.DISABLE);
        legacyPredictionGroup.setDepthTest(DepthTest.DISABLE);
        futureGhostGroup.setDepthTest(DepthTest.DISABLE);

        predictionPathGroup.getChildren().addAll(historyGhostGroup, legacyPredictionGroup, futureGhostGroup);
    }

    private CameraContainer cameraContainer;

    /**
     * Visual-only scale factor for prediction displacement (does not affect physics/collision).
     * Example: -Digt.pred.visScale=10
     */
    private static final double PREDICTION_VIS_SCALE =
            Double.parseDouble(System.getProperty("igt.pred.visScale", "1.0"));

    private static final double PREDICTION_VIS_MAX_LEN_MM =
            Double.parseDouble(System.getProperty("igt.pred.visMaxLenMm", "300.0"));

    private static final int PREDICTION_MAX_DASHES_PER_FRAME =
            Integer.parseInt(System.getProperty("igt.pred.visMaxDashes", "300"));

    /**
     * If false, render prediction/baseline as a solid polyline (cheapest + clearest for demos).
     * This avoids the "two green bars" effect from skipping every other segment.
     */
    private static final boolean PREDICTION_RENDER_DASHED =
            Boolean.parseBoolean(System.getProperty("igt.pred.dashed", "true"));

    /** When dashed, draw only the first fraction of a segment as the dash. */
    private static final double DASH_FRACTION_OF_SEGMENT =
            Double.parseDouble(System.getProperty("igt.pred.dashFrac", "0.45"));

    /** Disable marker spheres; keep dashed line + ghost needle. */
    private static final boolean SHOW_PREDICTION_SPHERES =
            Boolean.parseBoolean(System.getProperty("igt.pred.visSpheres", "false"));

    // Make the predicted line visually "prediction-like": orange and semi-transparent.
    private static final Color PREDICTION_COLOR = new Color(1.0, 0.35, 0.10, 0.70);

    /** Show simple baseline (constant velocity) polyline to diagnose NN frame/scale issues. */
    private static final boolean SHOW_LINEAR_BASELINE =
            Boolean.parseBoolean(System.getProperty("igt.pred.showBaseline", "false"));

    /**
     * Render the baseline as a SOLID polyline (recommended): clearer than dashed and much more stable visually.
     * You can still enable dashed rendering for the main prediction separately.
     */
    private static final boolean BASELINE_RENDER_DASHED =
            Boolean.parseBoolean(System.getProperty("igt.pred.baselineDashed", "false"));

    // Baseline is a diagnostic overlay; keep it a bit more subtle than the main prediction.
    private static final Color BASELINE_COLOR = new Color(0.20, 1.00, 0.25, 0.55);

    private static final double TIP_OFFSET_MM = shapes.NeedleProjection.DEFAULT_LEN_MM;

    /** Used by the UI to show the current trajectory visualization exaggeration factor. */
    public static double getVisualScaleForUi() {
        return PREDICTION_VIS_SCALE;
    }

    public Group getPredictionPathGroup() {
        return predictionPathGroup;
    }

    public void setCameraContainer(CameraContainer cameraContainer) {
        this.cameraContainer = cameraContainer;
    }


    /**
     * Clears ONLY transient prediction visuals (everything that represents "future" for the current frame).
     * Does NOT clear history bubbles or the internal history buffer.
     * Must be called on the JavaFX thread.
     */
    private void clearTransientPredictionVisualsFx() {
        legacyPredictionGroup.getChildren().clear();
        futureGhostGroup.getChildren().clear();
    }

    public void clear() {
        javafx.application.Platform.runLater(() -> {
            historyGhostGroup.getChildren().clear();
            clearTransientPredictionVisualsFx();
            internalTipHistory.clear();
            lastGhostDir = new Vector3D(1, 0, 0);
            lastStabilizedDir = new Vector3D(1, 0, 0);
        });
    }

    /**
     * Renders the prediction path as a future ghost needle only (Variant A).
     * Only draws the ghost needle, does not draw any arc, dashed path, or markers.
     * Uses the RAW (unscaled) prediction direction to avoid exaggerating tiny Y/Z drift.
     * Also manages internal ghost history so the blue bubble trail is always shown.
     */
    public void renderPredictionPath(List<Vector3D> path, List<Double> sigmasMm) {
        renderPredictionPath(path, sigmasMm, null);
    }

    /**
     * Render the primary prediction (NN or chosen path) plus an optional baseline path.
     * Baseline rendering is controlled by -Digt.pred.showBaseline.
     */
    public void renderPredictionPath(List<Vector3D> path, List<Double> sigmasMm, List<Vector3D> baselinePathReal) {
        renderPredictionPath(path, sigmasMm, baselinePathReal, TrackingTiming.DEFAULT_DT_S);
    }

    /**
     * Render prediction with explicit tracking dt.
     */
    public void renderPredictionPath(List<Vector3D> path, List<Double> sigmasMm, List<Vector3D> baselinePathReal, double dtS) {
        javafx.application.Platform.runLater(() -> {
            // Prediction must be transient: always remove visuals from the previous frame.
            clearTransientPredictionVisualsFx();

            // ------------------------------
            // Render-only scale clamping
            // ------------------------------
            // We allow a visual exaggeration (igt.pred.visScale), but cap the visible total length.
            // This prevents pathological cases where long horizon + large scale produce thousands
            // of dashes / cylinders and freeze the UI.
            double visScale = PREDICTION_VIS_SCALE;
            if (path != null && path.size() >= 2 && Double.isFinite(visScale) && visScale > 0) {
                double rawLen = polylineLen(path);
                if (Double.isFinite(rawLen) && rawLen > 1e-9) {
                    double scaledLen = rawLen * visScale;
                    if (scaledLen > PREDICTION_VIS_MAX_LEN_MM) {
                        visScale *= (PREDICTION_VIS_MAX_LEN_MM / scaledLen);
                    }
                }
            }

            List<Vector3D> baselineRender = baselinePathReal;
            if (baselineRender != null && baselineRender.size() >= 2 && Double.isFinite(visScale) && Math.abs(visScale - 1.0) > 1e-9) {
                baselineRender = applyVisualScaleFromTip(baselineRender, visScale);
            }

            if (SHOW_LINEAR_BASELINE && baselinePathReal != null && baselinePathReal.size() >= 2) {
                // Render baseline as a single cylinder from start -> end (no segment accumulation).
                addSingleSegmentToGroup(legacyPredictionGroup, baselineRender, BASELINE_COLOR, 2.2);
            }

            if (path == null || path.isEmpty()) {
                // Still redraw history (it may remain from previous frames).
                redrawInternalGhostHistory();
                return;
            }

            // Apply the final render-only scaling (keeps tip anchored).
            List<Vector3D> renderPathInput = path;
            if (renderPathInput.size() >= 2 && Double.isFinite(visScale) && Math.abs(visScale - 1.0) > 1e-9) {
                renderPathInput = applyVisualScaleFromTip(renderPathInput, visScale);
            }

            Vector3D tip = renderPathInput.get(0);
            if (tip == null) {
                redrawInternalGhostHistory();
                return;
            }

            // -----------------------------------------------------------------
            // Update INTERNAL ghost history (past bubbles) from the measured tip.
            // -----------------------------------------------------------------
            internalTipHistory.addLast(new Vector3D(tip.getX(), tip.getY(), tip.getZ()));
            while (internalTipHistory.size() > HISTORY_MAX_POINTS) {
                internalTipHistory.removeFirst();
            }
            redrawInternalGhostHistory();

            // ------------------------------
            // Special-case: 1-point prediction
            // ------------------------------
            // Treat as "end point in horizon". Draw a simple tip->end segment + end ghost.
            // This avoids CV flip-flop and provides a meaningful viz even when the NN provides only one point.
            if (renderPathInput.size() == 1) {
                Vector3D end = renderPathInput.get(0);
                if (end != null) {
                    // If the line would be zero-length, extend slightly along the last known direction.
                    Vector3D disp = new Vector3D(end.getX() - tip.getX(), end.getY() - tip.getY(), end.getZ() - tip.getZ());
                    if (disp.getMag() < 1e-6) {
                        Vector3D dir = stabilizeDirectionIfEnabled(lastGhostDir);
                        if (dir != null && dir.getMag() > 1e-9) {
                            dir = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
                            dir.setMag(PREDICTION_MIN_VISIBLE_LEN_MM);
                            end = new Vector3D(tip.getX() + dir.getX(), tip.getY() + dir.getY(), tip.getZ() + dir.getZ());
                        }
                    }

                    ArrayList<Vector3D> seg = new ArrayList<>(2);
                    seg.add(tip);
                    seg.add(end);
                    addSolidPathToGroup(legacyPredictionGroup, seg, PREDICTION_COLOR, PREDICTION_PATH_RADIUS_MM);

                    Vector3D dir = new Vector3D(end.getX() - tip.getX(), end.getY() - tip.getY(), end.getZ() - tip.getZ());
                    if (dir.getMag() > 1e-9) {
                        lastGhostDir = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
                        dir = stabilizeDirectionIfEnabled(dir);
                        addGhostNeedle(end, dir, 0.75);
                    }
                }
                return;
            }

            // --- Prediction polyline (orange) ---
            // We render this first so the ghost-needle can sit "on top" visually.
            if (renderPathInput.size() >= 2) {
                // IMPORTANT: keep node count bounded; PredictionManager already decimates,
                // and addDashedPathToGroup has its own dash budget.
                addDashedPathToGroup(legacyPredictionGroup, renderPathInput, PREDICTION_COLOR, PREDICTION_PATH_RADIUS_MM);
            }

            // Need at least 2 points to infer a direction.
            if (renderPathInput.size() < 2) {
                return;
            }

            Vector3D end = renderPathInput.get(renderPathInput.size() - 1);
            if (end == null) return;

            // If the predicted polyline is too short, extend it (render-only) along a stable direction.
            List<Vector3D> renderPath = renderPathInput;
            double totalLen = polylineLen(renderPathInput);
            if (Double.isFinite(totalLen) && totalLen > 0 && totalLen < PREDICTION_MIN_VISIBLE_LEN_MM) {
                Vector3D dir = bestDirection(tip, renderPathInput);
                dir = stabilizeDirectionIfEnabled(dir);
                if (dir.getMag() > 1e-9) {
                    dir.setMag(1.0);
                    Vector3D newEnd = new Vector3D(
                            tip.getX() + dir.getX() * PREDICTION_MIN_VISIBLE_LEN_MM,
                            tip.getY() + dir.getY() * PREDICTION_MIN_VISIBLE_LEN_MM,
                            tip.getZ() + dir.getZ() * PREDICTION_MIN_VISIBLE_LEN_MM
                    );
                    ArrayList<Vector3D> ext = new ArrayList<>(2);
                    ext.add(tip);
                    ext.add(newEnd);
                    renderPath = ext;
                    end = newEnd;
                }
            }

            // --- Ghost needle(s) ---
            if (SHOW_GHOST_NEEDLES_ALONG_PATH) {
                int n = Math.max(1, Math.min(GHOST_NEEDLE_COUNT, renderPath.size()));
                for (int i = 1; i <= n; i++) {
                    double t = (double) i / (double) (n + 1); // avoid exactly at tip/end
                    Vector3D p = sampleAlongPath(renderPath, t);
                    Vector3D dir = bestDirection(p, renderPath);
                    if (p == null) continue;
                    dir = stabilizeDirectionIfEnabled(dir);
                    addGhostNeedle(p, dir, 0.22 + 0.35 * t);
                }
            } else {
                // Preferred professional combo: ONE ghost needle at the end.
                Vector3D disp = new Vector3D(end.getX() - tip.getX(), end.getY() - tip.getY(), end.getZ() - tip.getZ());
                if (disp.getMag() > 1e-9) {
                    disp = stabilizeDirectionIfEnabled(disp);
                    addGhostNeedle(end, disp, 0.75);
                }
            }

            // Don't let liver/organ meshes occlude the ghost needle.
            //ghostGroup.setDepthTest(DepthTest.DISABLE);
         });
     }

    /**
     * Redraws the internal ghost history buffer (past bubbles) into historyGhostGroup.
     * Must be called on the JavaFX thread.
     */
    private void redrawInternalGhostHistory() {
        historyGhostGroup.getChildren().clear();
        if (internalTipHistory.isEmpty()) return;

        // Blue-ish ghost trail.
        Color c = new Color(0.20, 0.55, 1.00, 1.0);

        ArrayList<Vector3D> pts = new ArrayList<>(internalTipHistory);
        int n = pts.size();
        for (int i = 0; i < n; i++) {
            Vector3D p = pts.get(i);
            if (p == null) continue;

            // Oldest faint, newest strongest.
            double age01 = (double) i / (double) Math.max(1, n - 1);
            double alpha = 0.10 + 0.45 * age01;

            double r = 2.2; // mm
            Sphere s = new Sphere(r);
            s.setMaterial(new PhongMaterial(new Color(c.getRed(), c.getGreen(), c.getBlue(), alpha)));
            s.setTranslateX(p.getX());
            s.setTranslateY(p.getY());
            s.setTranslateZ(p.getZ());
            s.setDepthTest(DepthTest.DISABLE);
            historyGhostGroup.getChildren().add(s);
        }
    }

    private void addGhostNeedle(Vector3D tipWorld, Vector3D directionWorld, double alpha) {
        if (tipWorld == null || directionWorld == null) return;
        Vector3D dirN = new Vector3D(directionWorld.getX(), directionWorld.getY(), directionWorld.getZ());
        if (dirN.getMag() < 1e-9) return;
        dirN.setMag(1.0);

        double ghostLen = TIP_OFFSET_MM;
        Box ghostNeedle = new Box(
                ghostLen,
                PREDICTION_GHOST_NEEDLE_THICKNESS_MM,
                PREDICTION_GHOST_NEEDLE_THICKNESS_MM
        );

        Color base = PREDICTION_COLOR;
        ghostNeedle.setMaterial(new PhongMaterial(new Color(base.getRed(), base.getGreen(), base.getBlue(), VisualizationUtils.clamp(alpha, 0.05, 0.9))));

        ghostNeedle.setTranslateX(ghostLen / 2.0);
        Group ghostGroup = new Group(ghostNeedle);

        // Rotate local +X to world direction.
        Point3D from = new Point3D(1, 0, 0);
        Point3D to = new Point3D(dirN.getX(), dirN.getY(), dirN.getZ());
        Point3D axis = from.crossProduct(to);
        double axisLen = axis.magnitude();
        if (axisLen > 1e-9) {
            double angle = Math.toDegrees(Math.acos(Math.max(-1.0, Math.min(1.0,
                    from.normalize().dotProduct(to.normalize())))));
            ghostGroup.getTransforms().add(new Rotate(angle, axis));
        } else {
            double dot = from.normalize().dotProduct(to.normalize());
            if (dot < 0) {
                ghostGroup.getTransforms().add(new Rotate(180, new Point3D(0, 1, 0)));
            }
        }

        ghostGroup.setTranslateX(tipWorld.getX());
        ghostGroup.setTranslateY(tipWorld.getY());
        ghostGroup.setTranslateZ(tipWorld.getZ());
        ghostGroup.setDepthTest(DepthTest.DISABLE);

        futureGhostGroup.getChildren().add(ghostGroup);
    }

    private double polylineLen(List<Vector3D> pts) {
        if (pts == null || pts.size() < 2) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < pts.size() - 1; i++) {
            Vector3D a = pts.get(i);
            Vector3D b = pts.get(i + 1);
            if (a == null || b == null) continue;
            double d = a.distTo(b);
            if (Double.isFinite(d)) sum += d;
        }
        return sum;
    }

    /** Sample position along polyline by fraction t in [0..1]. */
    private Vector3D sampleAlongPath(List<Vector3D> pts, double t01) {
        if (pts == null || pts.size() < 2) return null;
        t01 = VisualizationUtils.clamp(t01, 0.0, 1.0);
        double total = polylineLen(pts);
        if (total < 1e-9) return pts.get(0);
        double target = total * t01;

        double acc = 0.0;
        for (int i = 0; i < pts.size() - 1; i++) {
            Vector3D a = pts.get(i);
            Vector3D b = pts.get(i + 1);
            if (a == null || b == null) continue;
            double seg = a.distTo(b);
            if (!Double.isFinite(seg) || seg < 1e-9) continue;
            if (acc + seg >= target) {
                double u = (target - acc) / seg;
                return new Vector3D(
                        a.getX() + u * (b.getX() - a.getX()),
                        a.getY() + u * (b.getY() - a.getY()),
                        a.getZ() + u * (b.getZ() - a.getZ())
                );
            }
            acc += seg;
        }
        return pts.get(pts.size() - 1);
    }

    /**
     * Choose a stable direction for a ghost needle: prefer end-start, else use lastGhostDir.
     * NOTE: This is the *raw* direction. Stabilization (if any) is applied separately.
     */
    private Vector3D bestDirection(Vector3D fromPoint, List<Vector3D> pts) {
        if (pts != null && pts.size() >= 2) {
            Vector3D a = pts.get(0);
            Vector3D b = pts.get(pts.size() - 1);
            if (a != null && b != null) {
                Vector3D d = new Vector3D(b.getX() - a.getX(), b.getY() - a.getY(), b.getZ() - a.getZ());
                if (d.getMag() > 1e-6) {
                    lastGhostDir = new Vector3D(d.getX(), d.getY(), d.getZ());
                    return d;
                }
            }
        }
        return new Vector3D(lastGhostDir.getX(), lastGhostDir.getY(), lastGhostDir.getZ());
    }

    /**
     * Computes direction stability from recent measured (internal history) steps.
     * Returns null if history is insufficient or unstable.
     */
    private Vector3D computeStableMeasuredDirectionOrNull() {
        if (internalTipHistory.size() < 3) return null;

        // Copy to list (small N) so we can index.
        ArrayList<Vector3D> pts = new ArrayList<>(internalTipHistory);
        int nPts = pts.size();
        int steps = Math.min(DIRECTION_STAB_WINDOW_STEPS, nPts - 1);
        if (steps < 2) return null;

        int start = nPts - 1 - steps;

        Vector3D sumDir = new Vector3D(0, 0, 0);
        double totalDisp = 0.0;

        double cosAccum = 0.0;
        int cosCount = 0;

        Vector3D prevStepUnit = null;

        for (int i = start + 1; i < nPts; i++) {
            Vector3D p0 = pts.get(i - 1);
            Vector3D p1 = pts.get(i);
            if (p0 == null || p1 == null) continue;

            Vector3D step = new Vector3D(p1.getX() - p0.getX(), p1.getY() - p0.getY(), p1.getZ() - p0.getZ());
            double mag = step.getMag();
            if (!Double.isFinite(mag) || mag < 1e-9) continue;

            totalDisp += mag;

            Vector3D unit = new Vector3D(step.getX(), step.getY(), step.getZ());
            unit.setMag(1.0);
            sumDir = new Vector3D(sumDir.getX() + unit.getX(), sumDir.getY() + unit.getY(), sumDir.getZ() + unit.getZ());

            if (prevStepUnit != null) {
                double cos = prevStepUnit.getX() * unit.getX() + prevStepUnit.getY() * unit.getY() + prevStepUnit.getZ() * unit.getZ();
                if (Double.isFinite(cos)) {
                    cosAccum += cos;
                    cosCount++;
                }
            }
            prevStepUnit = unit;
        }

        if (!Double.isFinite(totalDisp) || totalDisp < DIRECTION_STAB_MIN_WINDOW_DISP_MM) {
            return null;
        }

        if (cosCount > 0) {
            double avgCos = cosAccum / (double) cosCount;
            if (!Double.isFinite(avgCos) || avgCos < DIRECTION_STAB_MIN_AVG_COS) {
                return null;
            }
        }

        if (sumDir.getMag() < 1e-9) return null;
        sumDir.setMag(1.0);
        return sumDir;
    }

    /**
     * Apply optional direction stabilization for visualization.
     * Keeps magnitude (if any) but changes direction.
     */
    private Vector3D stabilizeDirectionIfEnabled(Vector3D rawDir) {
        if (rawDir == null) return null;

        double mag = rawDir.getMag();
        if (!Double.isFinite(mag) || mag < 1e-9) {
            return rawDir;
        }

        if (directionStabilizationMode == DirectionStabilizationMode.OFF) {
            return rawDir;
        }

        Vector3D measuredStable = computeStableMeasuredDirectionOrNull();
        if (measuredStable == null) {
            // Motion is not stable enough: do not force it.
            // Light temporal smoothing only (prevents jitter when NN direction is noisy).
            return emaBlendDirection(rawDir, DIRECTION_STAB_EMA_BETA);
        }

        Vector3D rawUnit = new Vector3D(rawDir.getX(), rawDir.getY(), rawDir.getZ());
        rawUnit.setMag(1.0);

        Vector3D targetUnit;
        if (directionStabilizationMode == DirectionStabilizationMode.HARD) {
            targetUnit = measuredStable;
        } else {
            // SOFT: blend towards measured direction using alpha.
            double a = VisualizationUtils.clamp(DIRECTION_STAB_SOFT_ALPHA, 0.0, 1.0);
            // alpha=1 -> raw, alpha=0 -> measured
            targetUnit = new Vector3D(
                    a * rawUnit.getX() + (1.0 - a) * measuredStable.getX(),
                    a * rawUnit.getY() + (1.0 - a) * measuredStable.getY(),
                    a * rawUnit.getZ() + (1.0 - a) * measuredStable.getZ()
            );
            if (targetUnit.getMag() < 1e-9) {
                targetUnit = measuredStable;
            } else {
                targetUnit.setMag(1.0);
            }
        }

        // Apply temporal smoothing on top so we don't snap.
        Vector3D smoothed = emaBlendDirection(targetUnit, DIRECTION_STAB_EMA_BETA);

        // Restore original magnitude.
        smoothed.setMag(mag);
        return smoothed;
    }

    /** EMA blend in direction-space (vector blend + renormalize). */
    private Vector3D emaBlendDirection(Vector3D dir, double beta) {
        if (dir == null) return null;
        double mag = dir.getMag();
        if (!Double.isFinite(mag) || mag < 1e-9) return dir;

        double b = VisualizationUtils.clamp(beta, 0.0, 1.0);

        Vector3D u = new Vector3D(dir.getX(), dir.getY(), dir.getZ());
        u.setMag(1.0);

        Vector3D prev = (lastStabilizedDir != null) ? new Vector3D(lastStabilizedDir.getX(), lastStabilizedDir.getY(), lastStabilizedDir.getZ()) : new Vector3D(1, 0, 0);
        if (prev.getMag() < 1e-9) prev = new Vector3D(1, 0, 0);
        prev.setMag(1.0);

        Vector3D blended = new Vector3D(
                prev.getX() * (1.0 - b) + u.getX() * b,
                prev.getY() * (1.0 - b) + u.getY() * b,
                prev.getZ() * (1.0 - b) + u.getZ() * b
        );
        if (blended.getMag() < 1e-9) {
            blended = u;
        } else {
            blended.setMag(1.0);
        }

        lastStabilizedDir = new Vector3D(blended.getX(), blended.getY(), blended.getZ());

        blended.setMag(mag);
        return blended;
    }

    /**
     * Renders the past trajectory as fading bubbles (ghost history).
     * Expected input: already-transformed tip positions in mm, oldest -> newest.
     */
    public void renderGhostHistory(List<Vector3D> tipHistoryMm) {
        javafx.application.Platform.runLater(() -> {
            historyGhostGroup.getChildren().clear();
            if (tipHistoryMm == null || tipHistoryMm.size() < 2) return;

            // Only show the last N points for readability.
            final int N = 14;
            int start = Math.max(0, tipHistoryMm.size() - N);

            // Blue-ish ghost trail.
            Color c = new Color(0.20, 0.55, 1.00, 1.0);

            for (int i = start; i < tipHistoryMm.size(); i++) {
                Vector3D p = tipHistoryMm.get(i);
                if (p == null) continue;

                // Fade older points.
                double age01 = (double) (i - start) / (double) Math.max(1, (tipHistoryMm.size() - 1 - start));
                double alpha = 0.10 + 0.45 * age01; // newest most visible

                double r = 2.2; // mm
                Sphere s = new Sphere(r);
                s.setMaterial(new PhongMaterial(new Color(c.getRed(), c.getGreen(), c.getBlue(), alpha)));
                s.setTranslateX(p.getX());
                s.setTranslateY(p.getY());
                s.setTranslateZ(p.getZ());
                // Always on top of meshes.
                s.setDepthTest(DepthTest.DISABLE);
                historyGhostGroup.getChildren().add(s);
            }
        });
    }

    /**
     * Interpolate additional points along the path for smoother dashed appearance.
     * @param path Original path
     * @param maxSegmentLength Maximum distance between interpolated points (in mm)
     * @return Interpolated path with more points
     */
    private List<Vector3D> interpolatePath(List<Vector3D> path, double maxSegmentLength) {
        if (path == null || path.size() < 2) return path;

        ArrayList<Vector3D> interpolated = new ArrayList<>();
        interpolated.add(path.get(0));

        for (int i = 0; i < path.size() - 1; i++) {
            Vector3D p1 = path.get(i);
            Vector3D p2 = path.get(i + 1);

            double distance = p1.distTo(p2);
            int numSegments = Math.max(1, (int) Math.ceil(distance / maxSegmentLength));

            // Add interpolated points
            for (int j = 1; j <= numSegments; j++) {
                double t = (double) j / (double) numSegments;
                Vector3D interpolatedPoint = new Vector3D(
                    p1.getX() + t * (p2.getX() - p1.getX()),
                    p1.getY() + t * (p2.getY() - p1.getY()),
                    p1.getZ() + t * (p2.getZ() - p1.getZ())
                );
                interpolated.add(interpolatedPoint);
            }
        }

        return interpolated;
    }

    /**
     * Apply a small lateral offset to the prediction polyline so it stays visible next to the instrument.
     * Offset direction is chosen perpendicular to the path tangent and roughly screen-facing.
     */
    private List<Vector3D> applyPredictionVisualOffset(List<Vector3D> path) {
        if (path == null || path.size() < 2) return path;

        // Choose a stable tangent near the start
        Vector3D p0 = path.get(0);
        Vector3D p1 = path.get(1);
        Vector3D tangent = new Vector3D(p1.getX() - p0.getX(), p1.getY() - p0.getY(), p1.getZ() - p0.getZ());
        if (tangent.getMag() < 1e-6) return path;
        tangent.setMag(1.0);

        // Screen-facing-ish direction: use camera forward (scene space)
        Vector3D viewDir = new Vector3D(0, 0, -1);
        try {
            if (cameraContainer != null && cameraContainer.getPerspectiveCamera() != null) {
                Camera cam = cameraContainer.getPerspectiveCamera();
                Point3D camP = cam.localToScene(Point3D.ZERO);
                Point3D camF = cam.localToScene(new Point3D(0, 0, -1));
                viewDir = new Vector3D(camF.getX() - camP.getX(), camF.getY() - camP.getY(), camF.getZ() - camP.getZ());
                if (viewDir.getMag() < 1e-6) viewDir = new Vector3D(0, 0, -1);
                viewDir.setMag(1.0);
            }
        } catch (Exception ignored) {
            // keep default
        }

        // Compute a lateral direction perpendicular to tangent
        Vector3D lateral = tangent.crossProduct(viewDir);
        if (lateral.getMag() < 1e-6) {
            lateral = tangent.crossProduct(new Vector3D(0, 1, 0));
        }
        if (lateral.getMag() < 1e-6) return path;
        lateral.setMag(PREDICTION_VISUAL_OFFSET_MM);

        ArrayList<Vector3D> out = new ArrayList<>(path.size());
        for (Vector3D p : path) {
            out.add(new Vector3D(p.getX() + lateral.getX(), p.getY() + lateral.getY(), p.getZ() + lateral.getZ()));
        }
        return out;
    }

    /**
     * Scale displacement from the first point (needle tip) for visualization.
     * Keeps the first point unchanged so the prediction still starts at the tip.
     */
    private List<Vector3D> applyVisualScaleFromTip(List<Vector3D> path, double scale) {
        if (path == null || path.size() < 2) return path;
        if (!Double.isFinite(scale) || scale <= 0.0 || Math.abs(scale - 1.0) < 1e-9) {
            return path;
        }

        Vector3D tip = path.get(0);
        if (tip == null) return path;

        ArrayList<Vector3D> out = new ArrayList<>(path.size());
        out.add(tip);
        for (int i = 1; i < path.size(); i++) {
            Vector3D p = path.get(i);
            if (p == null) {
                out.add(null);
                continue;
            }
            double dx = p.getX() - tip.getX();
            double dy = p.getY() - tip.getY();
            double dz = p.getZ() - tip.getZ();
            out.add(new Vector3D(tip.getX() + dx * scale, tip.getY() + dy * scale, tip.getZ() + dz * scale));
        }
        return out;
    }


    private void addDashedPathToGroup(Group targetGroup, List<Vector3D> path, Color color, double radiusMm) {
        if (targetGroup == null || path == null || path.size() < 2) return;

        // Solid mode
        if (!PREDICTION_RENDER_DASHED) {
            addSolidPathToGroup(targetGroup, path, color, radiusMm);
            return;
        }

        // If the whole path is very short, render solid (looks cleaner than 1–2 tiny dashes).
        double totalLen = polylineLen(path);
        if (!Double.isFinite(totalLen) || totalLen < PREDICTION_SOLID_IF_SHORT_MM) {
            addSingleSegmentToGroup(targetGroup, path, color, radiusMm);
            return;
        }

        final double dashLen = Math.max(0.2, PREDICTION_DASH_LEN_MM);
        final double gapLen  = Math.max(0.0, PREDICTION_DASH_GAP_MM);
        final double pattern = dashLen + gapLen;

        PhongMaterial mat = new PhongMaterial(color);

        int created = 0;

        for (int i = 0; i < path.size() - 1; i++) {
            Vector3D a = path.get(i);
            Vector3D b = path.get(i + 1);
            if (a == null || b == null) continue;

            double segLen = a.distTo(b);
            if (!Double.isFinite(segLen) || segLen < PREDICTION_MIN_SEGMENT_MM) continue;

            // If this segment is extremely short, draw it solid (avoids flickering micro-dashes).
            if (segLen < pattern * 0.75) {
                Cylinder seg = VisualizationUtils.createLine(a, b, radiusMm);
                seg.setMaterial(mat);
                seg.setDepthTest(DepthTest.DISABLE);
                targetGroup.getChildren().add(seg);
                created++;
                if (created >= PREDICTION_MAX_DASHES_PER_FRAME) break;
                continue;
            }

            // Walk along the segment and place dash cylinders
            double ux = (b.getX() - a.getX()) / segLen;
            double uy = (b.getY() - a.getY()) / segLen;
            double uz = (b.getZ() - a.getZ()) / segLen;

            double s = 0.0;
            while (s < segLen) {
                double dashStart = s;
                double dashEnd = Math.min(s + dashLen, segLen);

                // dash segment endpoints
                Vector3D p0 = new Vector3D(
                        a.getX() + ux * dashStart,
                        a.getY() + uy * dashStart,
                        a.getZ() + uz * dashStart
                );
                Vector3D p1 = new Vector3D(
                        a.getX() + ux * dashEnd,
                        a.getY() + uy * dashEnd,
                        a.getZ() + uz * dashEnd
                );

                // Only draw if visible length
                if (p0.distTo(p1) >= PREDICTION_MIN_SEGMENT_MM) {
                    Cylinder dash = VisualizationUtils.createLine(p0, p1, radiusMm);
                    dash.setMaterial(mat);
                    dash.setDepthTest(DepthTest.DISABLE);
                    targetGroup.getChildren().add(dash);
                    created++;
                    if (created >= PREDICTION_MAX_DASHES_PER_FRAME) break;
                }

                s += pattern;
            }

            if (created >= PREDICTION_MAX_DASHES_PER_FRAME) break;
        }
    }

    // Draw a solid polyline as cylinders for every segment (bounded by upstream decimation).
    private void addSolidPathToGroup(Group targetGroup, List<Vector3D> path, Color color, double radiusMm) {
        if (targetGroup == null || path == null || path.size() < 2) return;
        PhongMaterial mat = new PhongMaterial(color);
        for (int i = 0; i < path.size() - 1; i++) {
            Vector3D a = path.get(i);
            Vector3D b = path.get(i + 1);
            if (a == null || b == null) continue;
            if (a.distTo(b) < 1e-9) continue;
            Cylinder seg = VisualizationUtils.createLine(a, b, radiusMm);
            seg.setMaterial(mat);
            seg.setDepthTest(DepthTest.DISABLE);
            targetGroup.getChildren().add(seg);
        }
    }

    /** Render the whole path as ONE segment (start -> end). */
    private void addSingleSegmentToGroup(Group targetGroup, List<Vector3D> path, Color color, double radiusMm) {
        if (targetGroup == null || path == null || path.size() < 2) return;

        Vector3D a = path.get(0);
        Vector3D b = path.get(path.size() - 1);
        if (a == null || b == null) return;

        Cylinder seg = VisualizationUtils.createLine(a, b, radiusMm);
        seg.setMaterial(new PhongMaterial(color));
        seg.setDepthTest(DepthTest.DISABLE);
        targetGroup.getChildren().add(seg);
    }

    /** Render multiple ghost needles along the predicted path (clearer than a single end needle). */
    private static final boolean SHOW_GHOST_NEEDLES_ALONG_PATH =
            Boolean.parseBoolean(System.getProperty("igt.pred.ghostNeedles", "false"));

    /** How many ghost needles to place along the prediction path. */
    private static final int GHOST_NEEDLE_COUNT =
            Integer.parseInt(System.getProperty("igt.pred.ghostNeedleCount", "1"));

    /** If prediction length is shorter than this (mm), extend render-only visuals to this length. */
    private static final double PREDICTION_MIN_VISIBLE_LEN_MM =
            Double.parseDouble(System.getProperty("igt.pred.minVisibleMm", String.valueOf(PREDICTION_MIN_VISIBLE_TOTAL_MM)));

    // --- Direction stabilization tuning (system properties) ---

    /** Minimum motion (mm) over the gating window required to consider direction stable. */
    private static final double DIRECTION_STAB_MIN_WINDOW_DISP_MM =
            Double.parseDouble(System.getProperty("igt.pred.stabilizeMinWindowDispMm", "2.0"));

    /**
     * If the average cosine similarity between consecutive motion steps is below this,
     * we consider the motion direction unstable and disable stabilization.
     */
    private static final double DIRECTION_STAB_MIN_AVG_COS =
            Double.parseDouble(System.getProperty("igt.pred.stabilizeMinAvgCos", "0.985"));

    /** How many recent steps from internalTipHistory to use (needs >=2). */
    private static final int DIRECTION_STAB_WINDOW_STEPS =
            Integer.parseInt(System.getProperty("igt.pred.stabilizeWindowSteps", "8"));

    /** Weight for soft blending: 0 -> pure measured, 1 -> pure prediction. */
    private static final double DIRECTION_STAB_SOFT_ALPHA =
            Double.parseDouble(System.getProperty("igt.pred.stabilizeSoftAlpha", "0.75"));

    /** Additional temporal smoothing for the stabilized direction (EMA in direction-space). */
    private static final double DIRECTION_STAB_EMA_BETA =
            Double.parseDouble(System.getProperty("igt.pred.stabilizeEmaBeta", "0.35"));
}
