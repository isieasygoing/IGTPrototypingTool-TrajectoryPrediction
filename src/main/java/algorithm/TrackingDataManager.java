package algorithm;

import inputOutput.TempTool;
import inputOutput.AbstractTrackingDataSource;
import util.Vector3D;

import java.util.ArrayList;
import java.util.List;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * The class TrackingDataManager represents the interface between the GUI and
 * data from InputOutput. It manages all collected tracking data.
 */
public class TrackingDataManager {

    List<Tool> tools = new ArrayList<>();
    private AbstractTrackingDataSource source;
    private final Logger logger = Logger.getLogger(this.getClass().getName());

    /**
     * If true, derive a reasonable orientation from position deltas when the recorded quaternion is identity.
     * Useful for demo CSVs that only contain positions.
     * Enable via: -Digt.tool.autoOrientation=true
     */
    private static final boolean AUTO_ORIENTATION_FROM_MOTION =
            Boolean.parseBoolean(System.getProperty("igt.tool.autoOrientation", "true"));

    /** Threshold (mm) below which we consider the tool "still" and keep the previous orientation. */
    private static final double AUTO_ORIENTATION_STILL_MM =
            Double.parseDouble(System.getProperty("igt.tool.autoOrientationStillMm", "0.2"));

    /** Quaternion considered identity if within this epsilon. */
    private static final double AUTO_ORIENTATION_IDENTITY_EPS =
            Double.parseDouble(System.getProperty("igt.tool.autoOrientationIdentityEps", "1e-6"));

    /** Tool forward axis convention. Default is -X to match Tool.getNeedleDirection() default. */
    private static final OrientationUtil.Axis TOOL_FORWARD_AXIS = OrientationUtil.Axis.parse(
            System.getProperty("igt.tool.forwardAxis", "-X"),
            OrientationUtil.Axis.NEG_X
    );

    /** Preferred world up for roll stabilization. */
    private static final Vector3D WORLD_UP = new Vector3D(
            Double.parseDouble(System.getProperty("igt.tool.worldUpX", "0")),
            Double.parseDouble(System.getProperty("igt.tool.worldUpY", "1")),
            Double.parseDouble(System.getProperty("igt.tool.worldUpZ", "0"))
    );

    // Last derived orientation per tool name (so we can keep it during still frames)
    private final java.util.Map<String, util.Quaternion> lastDerivedRotationByTool = new java.util.HashMap<>();

    public List<Tool> getToolMeasures() {
        return tools;
    }

    /**
     * Restarts all measurements: resets
     * the internal list of tools.
     */
    public void restartMeasurements() {
        tools = new ArrayList<>();
    }

    /**
     * The method getNextData calls method update, which is from inputOutput,
     * creates from return value of update a measurement and adds this tool
     *
     * @param countToGetNext - number of the reloaded data
     * @return toolMeasures
     */
    public List<Tool> getNextData(int countToGetNext) {

        if (source == null) {
            logger.log(Level.WARNING, "Tracking data source is not set. Aborting!");
            return tools;
        }

        for (double i = 1; i <= countToGetNext; i++) {
            /* from return value of update a new measurement will be created */
            List<TempTool> tempTools = source.getLastToolList();

            if (tempTools.isEmpty()) {
                logger.log(Level.WARNING, "Toollist is empty.");
                break;
            }

            for (TempTool tempTool : tempTools) {
                Measurement measurement = new Measurement(tempTool);
                maybeDeriveOrientationFromMotion(measurement);
                addMeasurementToTool(measurement);
            }

        }

        return tools;
    }

    private void maybeDeriveOrientationFromMotion(Measurement m) {
        if (!AUTO_ORIENTATION_FROM_MOTION || m == null) return;
        if (m.getToolname() == null || m.getToolname().isBlank()) return;

        util.Quaternion q = m.getRotation();
        if (!OrientationUtil.isNearIdentity(q, AUTO_ORIENTATION_IDENTITY_EPS)) {
            // Rotation is already meaningful -> also refresh the cache
            lastDerivedRotationByTool.put(m.getToolname(), q);
            return;
        }

        // Find previous measurement for this tool
        Tool tool = null;
        for (Tool t : tools) {
            if (t != null && m.getToolname().equals(t.getName())) {
                tool = t;
                break;
            }
        }
        if (tool == null) {
            // Tool not created yet: keep identity for the first sample
            return;
        }

        List<Measurement> hist = tool.getMeasurement();
        if (hist == null || hist.isEmpty()) {
            return;
        }

        Measurement prev = hist.get(hist.size() - 1);
        if (prev == null || prev.getPos() == null || m.getPos() == null) return;

        Vector3D v = new Vector3D(
                m.getPos().getX() - prev.getPos().getX(),
                m.getPos().getY() - prev.getPos().getY(),
                m.getPos().getZ() - prev.getPos().getZ()
        );
        double len = v.getMag();

        util.Quaternion lastQ = lastDerivedRotationByTool.get(m.getToolname());
        if (len < AUTO_ORIENTATION_STILL_MM) {
            // Still: reuse last derived rotation if available
            if (lastQ != null) {
                m.setRotation(lastQ);
            }
            return;
        }

        // Use motion direction as forward. (If your needle points opposite motion, flip axis via -Digt.tool.forwardAxis)
        util.Quaternion derived = OrientationUtil.buildQuaternionFromForward(v, WORLD_UP, TOOL_FORWARD_AXIS);
        if (derived != null) {
            m.setRotation(derived);
            lastDerivedRotationByTool.put(m.getToolname(), derived);
        }
    }

    public AbstractTrackingDataSource getSource() {
        return source;
    }

    /**
     * @param source Sets the TrackingDataSource that is used to get all data.
     */
    public void setSource(AbstractTrackingDataSource source) {
        this.source = source;
    }

    /**
     * This methods manages the tools. AddMeasurementToTool controls if a tool
     * with this name exists. If there is already a tool with this name, then
     * the method adds the new measurements to this tool. If there is no
     * tool with this name,then a new tool is created
     *
     * @param measurement - variable of type Measurement
     */

    private void addMeasurementToTool(Measurement measurement) {

        /* Check if tool exists */
        for (Tool tool : tools) {
            if (tool.getName().equals(measurement.getToolname())) {

                /* added new measurements to the tool */
                tool.addMeasurement(measurement);
                return;
            }
        }

        /* creation of a new tool */
        Tool newTool = new Tool(measurement.getToolname());
        newTool.addMeasurement(measurement);
        tools.add(newTool);
    }
}
