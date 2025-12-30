package algorithm;

import util.Matrix3D;
import util.Quaternion;
import util.Vector3D;

/**
 * Utilities to build a stable orientation from positional motion.
 *
 * This is mainly used for demo/CSV playback when the recorded quaternion is Identity
 * (or missing) and we still want a reasonable needle direction.
 */
public final class OrientationUtil {

    private OrientationUtil() {
    }

    public enum Axis {
        POS_X, NEG_X,
        POS_Y, NEG_Y,
        POS_Z, NEG_Z;

        public static Axis parse(String s, Axis fallback) {
            if (s == null) return fallback;
            String t = s.trim().toUpperCase();
            return switch (t) {
                case "+X", "X", "POS_X" -> POS_X;
                case "-X", "NEG_X" -> NEG_X;
                case "+Y", "Y", "POS_Y" -> POS_Y;
                case "-Y", "NEG_Y" -> NEG_Y;
                case "+Z", "Z", "POS_Z" -> POS_Z;
                case "-Z", "NEG_Z" -> NEG_Z;
                default -> fallback;
            };
        }

        public Vector3D asVector() {
            return switch (this) {
                case POS_X -> new Vector3D(1, 0, 0);
                case NEG_X -> new Vector3D(-1, 0, 0);
                case POS_Y -> new Vector3D(0, 1, 0);
                case NEG_Y -> new Vector3D(0, -1, 0);
                case POS_Z -> new Vector3D(0, 0, 1);
                case NEG_Z -> new Vector3D(0, 0, -1);
            };
        }
    }

    /**
     * Build a right-handed rotation matrix from forward direction and a preferred worldUp.
     * The returned matrix maps the tool-local basis into world basis, with toolForwardAxis aligned to forward.
     */
    public static Quaternion buildQuaternionFromForward(Vector3D forwardWorld, Vector3D worldUpHint, Axis toolForwardAxis) {
        if (forwardWorld == null || forwardWorld.getMag() < 1e-9) {
            return new Quaternion(1, 0, 0, 0);
        }

        Vector3D f = new Vector3D(forwardWorld.getX(), forwardWorld.getY(), forwardWorld.getZ());
        f.setMag(1.0);

        Vector3D up = (worldUpHint == null) ? new Vector3D(0, 1, 0) : new Vector3D(worldUpHint.getX(), worldUpHint.getY(), worldUpHint.getZ());
        if (up.getMag() < 1e-9) up = new Vector3D(0, 1, 0);
        up.setMag(1.0);

        // Build an orthonormal basis: right = up x forward, up' = forward x right
        Vector3D right = up.crossProduct(f);
        if (right.getMag() < 1e-9) {
            // forward parallel to up: choose an alternate up
            up = new Vector3D(1, 0, 0);
            right = up.crossProduct(f);
        }
        if (right.getMag() < 1e-9) {
            return new Quaternion(1, 0, 0, 0);
        }
        right.setMag(1.0);

        Vector3D up2 = f.crossProduct(right);
        if (up2.getMag() < 1e-9) {
            return new Quaternion(1, 0, 0, 0);
        }
        up2.setMag(1.0);

        // We need a rotation matrix that maps tool-local axes to world axes.
        // We express tool basis (x,y,z) in world. We know what toolForwardAxis should align to f.
        // We'll set the world directions of tool-local X/Y/Z depending on which local axis is forward.

        Vector3D xW;
        Vector3D yW;
        Vector3D zW;

        switch (toolForwardAxis) {
            case POS_X -> {
                xW = f;
                yW = up2;
                zW = right;
            }
            case NEG_X -> {
                xW = new Vector3D(-f.getX(), -f.getY(), -f.getZ());
                yW = up2;
                zW = right;
            }
            case POS_Y -> {
                yW = f;
                zW = right;
                xW = up2;
            }
            case NEG_Y -> {
                yW = new Vector3D(-f.getX(), -f.getY(), -f.getZ());
                zW = right;
                xW = up2;
            }
            case POS_Z -> {
                zW = f;
                xW = right;
                yW = up2;
            }
            case NEG_Z -> {
                zW = new Vector3D(-f.getX(), -f.getY(), -f.getZ());
                xW = right;
                yW = up2;
            }
            default -> {
                // fallback
                xW = f;
                yW = up2;
                zW = right;
            }
        }

        // Columns are the world vectors of local basis.
        double[] m = new double[] {
                xW.getX(), yW.getX(), zW.getX(),
                xW.getY(), yW.getY(), zW.getY(),
                xW.getZ(), yW.getZ(), zW.getZ()
        };
        Matrix3D rot = new Matrix3D(m);
        return new Quaternion().fromRotationMatrix(rot).normalized();
    }

    public static boolean isNearIdentity(Quaternion q, double eps) {
        if (q == null) return true;
        // identity can be (1,0,0,0) or (-1,0,0,0)
        double dw1 = Math.abs(q.getW() - 1.0);
        double dw2 = Math.abs(q.getW() + 1.0);
        double dx = Math.abs(q.getX());
        double dy = Math.abs(q.getY());
        double dz = Math.abs(q.getZ());
        return (Math.min(dw1, dw2) < eps) && dx < eps && dy < eps && dz < eps;
    }
}

