package algorithm;

import javafx.scene.control.Label;
import javafx.scene.layout.HBox;
import javafx.scene.paint.Color;
import shapes.STLModel;
import javafx.scene.shape.MeshView;
import util.Vector3D;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Collections;

// CollisionManager handles collision detection and warning updates
public class CollisionManager {
    private static final double CONTACT_EPS_MM_DEFAULT = 0.5;
    private static final double WARN_MARGIN_MM_DEFAULT = 10.0;
    private static final double FALLBACK_DT_S =
            Double.parseDouble(System.getProperty("igt.tracking.dtS", String.valueOf(TrackingTiming.DEFAULT_DT_S)));

    private volatile double contactEpsMm = CONTACT_EPS_MM_DEFAULT;
    private volatile double warnMarginMm = WARN_MARGIN_MM_DEFAULT;
    private boolean showDebugLogs = true;

    private Label statusLabel;
    private Label warningLabel;
    private HBox collisionStatusBox;
    private final Map<String, Label> collisionStatusLabelsByTool = new LinkedHashMap<>();

    private volatile double lastEstimatedDtS = FALLBACK_DT_S;

    public void setContactEpsMm(double mm) {
        if (!Double.isFinite(mm)) return;
        this.contactEpsMm = Math.max(0.0, Math.min(2.0, mm));
    }

    public double getContactEpsMm() {
        return contactEpsMm;
    }

    public void setWarnMarginMm(double mm) {
        if (!Double.isFinite(mm)) return;
        this.warnMarginMm = Math.max(0.0, Math.min(50.0, mm));
    }

    public double getWarnMarginMm() {
        return warnMarginMm;
    }

    public void setShowDebugLogs(boolean showDebugLogs) {
        this.showDebugLogs = showDebugLogs;
    }

    public boolean isShowDebugLogs() {
        return showDebugLogs;
    }

    public void injectStatusLabel(Label statusLabel) {
        this.statusLabel = statusLabel;
    }

    public void injectWarningLabel(Label warningLabel) {
        this.warningLabel = warningLabel;
        if (this.warningLabel != null) {
            this.warningLabel.setWrapText(true);
        }
    }

    public void injectCollisionStatusBox(HBox collisionStatusBox) {
        this.collisionStatusBox = collisionStatusBox;
    }

    public void clear() {
        collisionStatusLabelsByTool.clear();
        if (collisionStatusBox != null) {
            javafx.application.Platform.runLater(() -> collisionStatusBox.getChildren().clear());
        }
    }

    // Update active tools and remove status labels for inactive tools
    public void updateActiveTools(List<Tool> tools) {
        Set<String> activeToolNames = new LinkedHashSet<>();
        for (Tool t : tools) {
            if (t != null && t.getName() != null) activeToolNames.add(t.getName());
        }
        removeToolStatusLabelsNotIn(activeToolNames);
    }

    // Remove status labels for tools that are no longer active
    private void removeToolStatusLabelsNotIn(Set<String> activeToolNames) {
        if (activeToolNames == null) activeToolNames = Collections.emptySet();

        List<String> toRemove = new ArrayList<>();
        for (String name : collisionStatusLabelsByTool.keySet()) {
            if (!activeToolNames.contains(name)) {
                toRemove.add(name);
            }
        }

        if (toRemove.isEmpty()) return;

        for (String name : toRemove) {
            Label lbl = collisionStatusLabelsByTool.remove(name);
            if (lbl != null && collisionStatusBox != null) {
                javafx.application.Platform.runLater(() -> collisionStatusBox.getChildren().remove(lbl));
            }
        }
    }

    // Get or create a status label for a specific tool
    private Label getOrCreateToolStatusLabel(String toolName) {
        if (toolName == null || toolName.isBlank()) toolName = "Tool";
        Label existing = collisionStatusLabelsByTool.get(toolName);
        if (existing != null) return existing;

        Label lbl = new Label(toolName);
        lbl.setStyle("-fx-font-weight: bold;");
        lbl.setTextFill(Color.DARKGREEN);
        collisionStatusLabelsByTool.put(toolName, lbl);

        if (collisionStatusBox != null) {
            javafx.application.Platform.runLater(() -> collisionStatusBox.getChildren().add(lbl));
        }

        return lbl;
    }

    // Check collisions along a path for a specific tool against a list of STL models
    public void checkCollisions(String toolName, List<Vector3D> path, ArrayList<STLModel> stlModels) {
        if (stlModels == null || stlModels.isEmpty()) return;
        if (path == null || path.isEmpty()) {
            updateWarning(toolName, Double.MAX_VALUE, -1, null, false, false);
            return;
        }

        // Try to keep collision time estimate consistent with the current tracking rate.
        // Path index -> seconds uses dt inferred from timestamps elsewhere; we cache it here.
        // If prediction/history are running, this will stay accurate. Otherwise we use fallback.
        // (For perfect accuracy you'd pass dt through, but this keeps the API stable.)
        // lastEstimatedDtS can be updated by other callers if needed.

        boolean contactEpsHit = false;
        boolean insideHit = false;
        double minDistance = Double.MAX_VALUE;
        String minDistanceModelName = null;
        int earliestContactIndex = -1;
        String earliestContactModelName = null;
        final double broadPhaseMarginMm = 70.0;

        for (int i = 0; i < path.size(); i++) {
            Vector3D parentPoint = path.get(i);

            for (STLModel model : stlModels) {
                if (model == null || model.getMeshView() == null) continue;
                MeshView meshView = model.getMeshView();
                javafx.geometry.Bounds bounds = meshView.getBoundsInParent();

                double dx = Math.max(bounds.getMinX() - parentPoint.getX(), Math.max(0, parentPoint.getX() - bounds.getMaxX()));
                double dy = Math.max(bounds.getMinY() - parentPoint.getY(), Math.max(0, parentPoint.getY() - bounds.getMaxY()));
                double dz = Math.max(bounds.getMinZ() - parentPoint.getZ(), Math.max(0, parentPoint.getZ() - bounds.getMaxZ()));
                double aabbDist = Math.sqrt(dx * dx + dy * dy + dz * dz);

                boolean useNarrowPhase = aabbDist <= broadPhaseMarginMm;
                double dist = aabbDist;
                boolean insideMesh = false;
                if (useNarrowPhase) {
                    try {
                        javafx.geometry.Point3D local = meshView.parentToLocal(new javafx.geometry.Point3D(
                                parentPoint.getX(), parentPoint.getY(), parentPoint.getZ()));
                        double signed = MeshCollision.signedDistancePointToMesh(meshView.getMesh(), local.getX(), local.getY(), local.getZ());
                        if (Double.isFinite(signed)) {
                            insideMesh = signed < 0.0;
                            dist = Math.abs(signed);
                        }
                    } catch (Exception ignored) {
                    }
                }

                if (dist < minDistance) {
                    minDistance = dist;
                    minDistanceModelName = model.getName();
                }

                boolean surfaceContact = dist <= contactEpsMm;
                boolean inside = insideMesh;
                if (inside || surfaceContact) {
                    contactEpsHit = true;
                    if (inside) insideHit = true;

                    if (i == 0) {
                        earliestContactIndex = 0;
                        earliestContactModelName = model.getName();
                    } else if (earliestContactIndex == -1 || i < earliestContactIndex) {
                        earliestContactIndex = i;
                        earliestContactModelName = model.getName();
                    }

                    minDistance = 0;
                    minDistanceModelName = model.getName();
                }
            }

            if (earliestContactIndex == 0) break;
        }

        if (minDistance == Double.MAX_VALUE) {
            updateWarning(toolName, Double.MAX_VALUE, -1, null, false, false);
            return;
        }

        int collisionIndex = earliestContactIndex;
        String collisionModelName = (collisionIndex >= 0) ? earliestContactModelName : minDistanceModelName;

        updateWarning(toolName, minDistance, collisionIndex, collisionModelName, contactEpsHit, insideHit);
    }

    // Update the warning/status labels based on collision information
    public void updateWarning(String toolName, double distance, int collisionIndex, String modelName, boolean contactEpsHit, boolean insideHit) {
         javafx.application.Platform.runLater(() -> {
             if (warningLabel == null && (collisionStatusBox == null) && statusLabel == null) return;

             Label toolLabel = getOrCreateToolStatusLabel(toolName);

            double dt = (Double.isFinite(lastEstimatedDtS) && lastEstimatedDtS > 0) ? lastEstimatedDtS : FALLBACK_DT_S;

             boolean collisionNow = collisionIndex == 0;
             boolean collisionFuture = collisionIndex > 0;

             String timeText = "";
             if (collisionFuture) {
                 timeText = String.format(" (in %.1fs)", collisionIndex * dt);
             }

             boolean visualProximityHit = contactEpsHit || insideHit;

            String reason;
            if (collisionNow) {
                reason = "contact-now";
            } else if (collisionFuture) {
                reason = "predicted-contact";
            } else if (Double.isFinite(distance) && distance <= warnMarginMm) {
                reason = "proximity-warning";
            } else {
                reason = "safe";
            }

            String debugBlock = "";
            if (showDebugLogs) {
                debugBlock = formatCollisionDebugSuffix(distance, collisionIndex, dt, modelName, contactEpsHit, insideHit, visualProximityHit, reason);
            }

            if (collisionNow) {
                setCollisionStatusText(toolLabel, toolName, "DANGER", "DANGER: surface contact", debugBlock, Color.RED);
                return;
            }

            if (collisionFuture) {
                setCollisionStatusText(toolLabel, toolName, "CAUTION", "Collision imminent" + timeText, debugBlock, Color.ORANGE);
                return;
            }

            if (Double.isFinite(distance) && distance <= warnMarginMm) {
                String msg = String.format("CAUTION: close to surface (d=%.1f mm)", distance);
                setCollisionStatusText(toolLabel, toolName, "CAUTION", msg, debugBlock, Color.GOLDENROD);
                return;
            }

            String panelSummary;
            if (!Double.isFinite(distance) || distance == Double.MAX_VALUE) {
                panelSummary = "SAFE";
            } else {
                panelSummary = String.format("SAFE (min distance: %.1f mm)", distance);
            }
            setCollisionStatusText(toolLabel, toolName, "SAFE", panelSummary, debugBlock, Color.DARKGREEN);
         });
     }

     // Helper to set the collision status text and color
    private void setCollisionStatusText(Label toolLabel, String toolName, String compactFootbar, String panelSummary, String debugBlock, Color color) {
         String foot = (compactFootbar == null) ? "" : compactFootbar.replace("\n", " ").trim();
         String panel = (panelSummary == null) ? "" : panelSummary.trim();

        String panelText;
        if (debugBlock != null && !debugBlock.isBlank()) {
            panelText = panel + "\n" + debugBlock;
        } else {
            panelText = panel;
        }

        if (warningLabel != null) {
            warningLabel.setText(panelText);
            warningLabel.setTextFill(color);
        }

        if (toolLabel != null) {
            String prefix = (toolName == null || toolName.isBlank()) ? "" : (toolName + ": ");
            toolLabel.setText(prefix + foot);
            toolLabel.setTextFill(color);
            if (statusLabel != null) {
                statusLabel.setText("");
            }
        } else if (statusLabel != null) {
            statusLabel.setText(foot);
            statusLabel.setTextFill(color);
        }
     }

     // Format a detailed debug suffix for collision information
    static String formatCollisionDebugSuffix(
            double distance,
            int collisionIndex,
            double dt,
            String modelName,
            boolean contactEpsHit,
            boolean insideHit,
            boolean visualProximityHit,
            String reason
    ) {
        String header = String.format(" [d=%.2fmm]", distance);
        String modelPart = (modelName == null || modelName.isBlank()) ? "" : ("\nmodel=" + modelName);
        String idxPart = "\nidx=" + collisionIndex;
        String tPart = collisionIndex >= 0 ? String.format("\nt=%.1fs", collisionIndex * dt) : "\nt=n/a";
        String flagsPart = "\nflags:"
                + " contactEpsHit=" + contactEpsHit
                + ", insideHit=" + insideHit
                + ", visualProximityHit=" + visualProximityHit
                + ", reason=" + reason;

        return header + modelPart + idxPart + tPart + flagsPart;
    }

    /**
     * Optionally update the cached dt used for collision timing text.
     * Callers may set this once per frame using timestamp-derived dt.
     */
    public void setEstimatedDtSeconds(double dtS) {
        if (!Double.isFinite(dtS) || dtS <= 0) return;
        this.lastEstimatedDtS = Math.max(0.001, Math.min(1.0, dtS));
    }
}
