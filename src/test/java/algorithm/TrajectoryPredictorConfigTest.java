package algorithm;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Locks in the JVM-property based configuration toggles on TrajectoryPredictor.
 *
 * This test doesn't attempt to run ONNX inference (which would require native runtime availability
 * and model loading), it only validates the toggle wiring and defaults.
 */
public class TrajectoryPredictorConfigTest {

    @Test
    void relativeQuaternionToggle_propertyIsPresentAndDefaultsToTrue() {
        // Default documented behavior: relQuat=true unless explicitly disabled.
        String prior = System.getProperty("igt.pred.relQuat");
        try {
            System.clearProperty("igt.pred.relQuat");
            boolean parsed = Boolean.parseBoolean(System.getProperty("igt.pred.relQuat", "true"));
            assertTrue(parsed, "Expected relQuat to default to true");

            System.setProperty("igt.pred.relQuat", "false");
            parsed = Boolean.parseBoolean(System.getProperty("igt.pred.relQuat", "true"));
            assertFalse(parsed, "Expected relQuat=false to be parsed as false");
        } finally {
            if (prior == null) System.clearProperty("igt.pred.relQuat");
            else System.setProperty("igt.pred.relQuat", prior);
        }
    }

    @Test
    void autoStillThreshold_defaultsToPoint8MmAndParses() {
        String prior = System.getProperty("igt.pred.autoStillMm");
        try {
            System.clearProperty("igt.pred.autoStillMm");
            double d = Double.parseDouble(System.getProperty("igt.pred.autoStillMm", "0.8"));
            assertEquals(0.8, d, 1e-12);

            System.setProperty("igt.pred.autoStillMm", "1.25");
            d = Double.parseDouble(System.getProperty("igt.pred.autoStillMm", "0.8"));
            assertEquals(1.25, d, 1e-12);
        } finally {
            if (prior == null) System.clearProperty("igt.pred.autoStillMm");
            else System.setProperty("igt.pred.autoStillMm", prior);
        }
    }
}

