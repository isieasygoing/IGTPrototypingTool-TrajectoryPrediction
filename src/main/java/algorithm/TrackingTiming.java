package algorithm;

import java.util.List;

/**
 * Small helper to estimate the tracking timestep (dt) from timestamps.
 *
 * CSV playback often runs at ~30Hz (dt~0.033s), while some parts of the app historically assumed 10Hz (dt=0.1s).
 * Using the wrong dt makes history windows and prediction horizons look "mickrig" or way too long.
 */
public final class TrackingTiming {

    private TrackingTiming() {
    }

    /** Default dt if we can't estimate (seconds). */
    public static final double DEFAULT_DT_S = 1.0 / 30.0;

    /**
     * Estimate dt from the last few measurements.
     *
     * @param measurements measurement list (chronological)
     * @param fallback fallback dt in seconds
     */
    public static double estimateDtSeconds(List<Measurement> measurements, double fallback) {
        if (measurements == null || measurements.size() < 2) return fallback;

        // Median dt over the last N intervals for robustness
        final int n = Math.min(10, measurements.size() - 1);
        double[] dts = new double[n];
        int k = 0;

        for (int i = measurements.size() - 1; i >= 1 && k < n; i--) {
            double t1 = measurements.get(i).getTimestamp();
            double t0 = measurements.get(i - 1).getTimestamp();
            double dtMs = t1 - t0;
            if (!Double.isFinite(dtMs) || dtMs <= 0) continue;
            dts[k++] = dtMs / 1000.0;
        }

        if (k == 0) return fallback;

        java.util.Arrays.sort(dts, 0, k);
        double med = dts[k / 2];

        // Clamp to a sane range (1000Hz..1Hz) to avoid insane timestamps ruining visuals.
        if (!Double.isFinite(med)) return fallback;
        return Math.max(0.001, Math.min(1.0, med));
    }
}

