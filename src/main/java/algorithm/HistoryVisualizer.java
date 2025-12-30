package algorithm;

import javafx.scene.Group;
import javafx.scene.paint.Color;
import javafx.scene.paint.PhongMaterial;
import javafx.scene.shape.Cylinder;
import javafx.scene.shape.Sphere;
import javafx.scene.DepthTest;
import util.Vector3D;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Logger;

// HistoryVisualizer is responsible for visualizing the historical path of a tool
public class HistoryVisualizer {
    private static final Logger logger = Logger.getLogger(HistoryVisualizer.class.getName());

    private static final int HISTORY_MAX_POINTS = 160;
    private static final int HISTORY_DECIMATED_TARGET = 80;
    private static final double HISTORY_LINE_RADIUS = 1.6;

    /** How much history to show (seconds). Default: 0.5s (last 500ms) */
    private static final double HISTORY_WINDOW_S =
            Double.parseDouble(System.getProperty("igt.hist.windowS", "0.5"));

    /** Fallback tracking dt (s) used when we can't estimate it from timestamps */
    private static final double FALLBACK_DT_S =
            Double.parseDouble(System.getProperty("igt.tracking.dtS", String.valueOf(TrackingTiming.DEFAULT_DT_S)));


    /**
     * Show history marker spheres (bubbles).
     * Disable via: -Digt.hist.spheres=false
     */
    private static final boolean SHOW_HISTORY_SPHERES =
            Boolean.parseBoolean(System.getProperty("igt.hist.spheres", "true"));

    /**
     * Render the connecting line.
     * Default is OFF when bubbles are on (so bubbles are easy to spot).
     * Enable via: -Digt.hist.line=true
     */
    private static final boolean SHOW_HISTORY_LINE =
            Boolean.parseBoolean(System.getProperty("igt.hist.line", "false"));

    /**
     * Bubble alpha (newest point). Increase if your scene lighting makes them hard to see.
     * Example: -Digt.hist.sphereAlpha=0.95
     */
    private static final double HISTORY_SPHERE_ALPHA =
            Double.parseDouble(System.getProperty("igt.hist.sphereAlpha", "0.90"));

    /** Slightly larger bubbles so they're discoverable in the default scene scale */
    private static final double HISTORY_MARKER_RADIUS_MM =
            Double.parseDouble(System.getProperty("igt.hist.sphereRadiusMm", "2.2"));

    /** Debug logging for history rendering. Enable via: -Digt.hist.debug=true */
    private static final boolean DEBUG_HISTORY =
            Boolean.parseBoolean(System.getProperty("igt.hist.debug", "false"));

    /** Debug: also draw a solid bright sphere at the newest point. Enable via: -Digt.hist.debugSphere=true */
    private static final boolean DEBUG_HISTORY_SPHERE =
            Boolean.parseBoolean(System.getProperty("igt.hist.debugSphere", "false"));

    private static final long DEBUG_THROTTLE_MS = 1000;
    private long lastDebugLogMs = 0L;

    private final Group historyPathGroup = new Group();

    /** Per-tool subgroups so multiple tools don't overwrite each other each frame */
    private final Map<String, Group> historyGroupsByTool = new HashMap<>();

    private static final String DEFAULT_TOOL_KEY = "__default__";

    public Group getHistoryPathGroup() {
        return historyPathGroup;
    }

    public void clear() {
        javafx.application.Platform.runLater(() -> {
            historyPathGroup.getChildren().clear();
            historyGroupsByTool.clear();
        });
    }

    /** Clears history only for a specific tool */
    public void clear(String toolName) {
        final String key = (toolName == null || toolName.isBlank()) ? DEFAULT_TOOL_KEY : toolName;
        javafx.application.Platform.runLater(() -> {
            Group g = historyGroupsByTool.get(key);
            if (g != null) g.getChildren().clear();
        });
    }

    public List<Vector3D> buildHistoryPath(Tool tool, List<Measurement> measurements) {
        List<Vector3D> historyPath = new ArrayList<>();
        if (measurements == null || measurements.isEmpty()) return historyPath;

        double dtS = TrackingTiming.estimateDtSeconds(measurements, FALLBACK_DT_S);

        int windowSamples = (int) Math.round(HISTORY_WINDOW_S / dtS);
        windowSamples = Math.max(2, windowSamples);

        int startIdx = Math.max(0, measurements.size() - Math.min(HISTORY_MAX_POINTS, windowSamples));
        for (int i = startIdx; i < measurements.size(); i++) {
            historyPath.add(tool.transformPoint(measurements.get(i).getPos()));
        }

        return decimateUniform(historyPath, HISTORY_DECIMATED_TARGET);
    }

    // Renders the ghost/history path with fading effect
    public void renderGhostHistory(List<Vector3D> path) {
        renderGhostHistory(DEFAULT_TOOL_KEY, path);
    }

    /**
     * Tool-aware history rendering.
     * Each tool's history is rendered into its own subgroup so multiple tools can be shown at once.
     */
    public void renderGhostHistory(String toolName, List<Vector3D> path) {
        final String key = (toolName == null || toolName.isBlank()) ? DEFAULT_TOOL_KEY : toolName;

        javafx.application.Platform.runLater(() -> {
            Group toolGroup = historyGroupsByTool.computeIfAbsent(key, __ -> {
                Group g = new Group();
                // keep insertion order stable-ish: add to root once
                historyPathGroup.getChildren().add(g);
                return g;
            });

            toolGroup.getChildren().clear();
            if (path == null || path.size() < 2) {
                if (DEBUG_HISTORY) {
                    long now = System.currentTimeMillis();
                    if (now - lastDebugLogMs > DEBUG_THROTTLE_MS) {
                        lastDebugLogMs = now;
                        logger.info(() -> "[HistoryDebug] tool=" + key + " path=" +
                                (path == null ? "null" : path.size()) + " (<2), groupChildren=" + toolGroup.getChildren().size());
                    }
                }
                return;
            }

            // Past = solid-ish thin cyan/blue line
            if (SHOW_HISTORY_LINE) {
                for (int i = 0; i < path.size() - 1; i++) {
                    double t = (path.size() <= 2) ? 1.0 : (double) i / (double) (path.size() - 2);
                    double alpha = VisualizationUtils.clamp(0.12 + 0.55 * t, 0.0, 0.65);
                    Color segColor = new Color(0.05, 0.55, 1.0, alpha);

                    Cylinder seg = VisualizationUtils.createLine(path.get(i), path.get(i + 1), HISTORY_LINE_RADIUS);
                    seg.setMaterial(new PhongMaterial(segColor));
                    seg.setDepthTest(DepthTest.ENABLE);
                    toolGroup.getChildren().add(seg);
                }
            }

            if (SHOW_HISTORY_SPHERES) {
                // Dynamic decimation: about ~12 bubbles max, independent of path length.
                // (Prevent clutter on long paths while still showing enough points on short paths.)
                final int everyN = Math.max(1, path.size() / 12);

                for (int i = 0; i < path.size(); i += everyN) {
                    double t = (path.size() <= 1) ? 1.0 : (double) i / (double) (path.size() - 1);
                    // newest most visible
                    double alpha = VisualizationUtils.clamp(0.20 + HISTORY_SPHERE_ALPHA * t, 0.0, 1.0);

                    // brighter cyan so it pops even on grey background
                    Color markerColor = new Color(0.10, 0.95, 1.0, alpha);

                    Sphere s = new Sphere(HISTORY_MARKER_RADIUS_MM);
                    Vector3D p = path.get(i);
                    s.setTranslateX(p.getX());
                    s.setTranslateY(p.getY());
                    s.setTranslateZ(p.getZ());
                    s.setMaterial(new PhongMaterial(markerColor));

                    // Don't let organ meshes "swallow" bubbles.
                    s.setDepthTest(DepthTest.DISABLE);

                    toolGroup.getChildren().add(s);
                }
            }

            if (DEBUG_HISTORY_SPHERE) {
                Vector3D p = path.get(path.size() - 1);
                if (p != null) {
                    Sphere s = new Sphere(Math.max(6.0, HISTORY_MARKER_RADIUS_MM * 3.0));
                    s.setTranslateX(p.getX());
                    s.setTranslateY(p.getY());
                    s.setTranslateZ(p.getZ());
                    s.setMaterial(new PhongMaterial(new Color(1.0, 0.0, 1.0, 1.0))); // bright magenta
                    // Keep debug marker visible even inside meshes.
                    s.setDepthTest(DepthTest.DISABLE);
                    toolGroup.getChildren().add(s);
                }
            }

            if (DEBUG_HISTORY) {
                long now = System.currentTimeMillis();
                if (now - lastDebugLogMs > DEBUG_THROTTLE_MS) {
                    lastDebugLogMs = now;
                    int spheres = 0;
                    int cyl = 0;
                    for (javafx.scene.Node n : toolGroup.getChildren()) {
                        if (n instanceof Sphere) spheres++;
                        else if (n instanceof Cylinder) cyl++;
                    }
                    int total = toolGroup.getChildren().size();
                    int rootTotal = historyPathGroup.getChildren().size();

                    final String msg = "[HistoryDebug] tool=" + key +
                            " path=" + path.size() +
                            " showSpheres=" + SHOW_HISTORY_SPHERES +
                            " showLine=" + SHOW_HISTORY_LINE +
                            " nodes(total=" + total + ", spheres=" + spheres + ", cyl=" + cyl + ")" +
                            " rootGroups=" + rootTotal;
                    logger.info(msg);
                }
            }
        });
    }

    // Uniformly decimates the path to the target number of points
    private List<Vector3D> decimateUniform(List<Vector3D> path, int targetPoints) {
        if (path == null) return new ArrayList<>();
        int n = path.size();
        if (targetPoints <= 0 || n <= targetPoints) return path;
        if (targetPoints == 1) {
            ArrayList<Vector3D> out = new ArrayList<>();
            out.add(path.get(n - 1));
            return out;
        }

        ArrayList<Vector3D> out = new ArrayList<>(targetPoints);
        out.add(path.get(0));

        double step = (double) (n - 1) / (double) (targetPoints - 1);
        for (int i = 1; i < targetPoints - 1; i++) {
            int idx = (int) Math.round(i * step);
            idx = Math.min(Math.max(idx, 1), n - 2);
            out.add(path.get(idx));
        }

        out.add(path.get(n - 1));
        return out;
    }
}
