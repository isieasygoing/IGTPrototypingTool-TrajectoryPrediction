package algorithm;

import javafx.scene.shape.Mesh;
import javafx.scene.shape.TriangleMesh;

import java.util.Objects;

/**
 * Helper utilities for mesh-based collision/distance checks.
 *
 * All computations are in the mesh's LOCAL coordinate system.
 */
final class MeshCollision {

    private MeshCollision() {}

    /**
     * Minimum Euclidean distance from a point to a mesh surface.
     * Returns {@link Double#POSITIVE_INFINITY} if mesh isn't a {@link TriangleMesh}.
     */
    static double minDistancePointToMesh(Mesh mesh, double px, double py, double pz) {
        Objects.requireNonNull(mesh, "mesh");
        if (!(mesh instanceof TriangleMesh tm)) {
            return Double.POSITIVE_INFINITY;
        }

        float[] points = tm.getPoints().toArray(null);
        int[] faces = tm.getFaces().toArray(null);

        if (points == null || faces == null || faces.length < 6) {
            return Double.POSITIVE_INFINITY;
        }

        double min = Double.POSITIVE_INFINITY;

        // faces layout: [p0, t0, p1, t1, p2, t2] repeating
        for (int i = 0; i + 5 < faces.length; i += 6) {
            int p0 = faces[i] * 3;
            int p1 = faces[i + 2] * 3;
            int p2 = faces[i + 4] * 3;

            double ax = points[p0];
            double ay = points[p0 + 1];
            double az = points[p0 + 2];

            double bx = points[p1];
            double by = points[p1 + 1];
            double bz = points[p1 + 2];

            double cx = points[p2];
            double cy = points[p2 + 1];
            double cz = points[p2 + 2];

            double d = pointTriangleDistance(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz);
            if (d < min) {
                min = d;
                if (min == 0.0) {
                    return 0.0;
                }
            }
        }

        return min;
    }

    /**
     * Signed distance to the mesh surface.
     * - positive: point outside
     * - 0: on surface
     * - negative: point inside (based on ray casting parity test)
     */
    static double signedDistancePointToMesh(Mesh mesh, double px, double py, double pz) {
        double d = minDistancePointToMesh(mesh, px, py, pz);
        if (!Double.isFinite(d) || d == 0.0) return d;
        boolean inside = isPointInsideMesh(mesh, px, py, pz);
        return inside ? -d : d;
    }

    /**
     * Parity ray-cast method (odd intersections => inside).
     * Uses a +X ray from the query point. Robustness is handled by a small Y/Z jitter.
     */
    static boolean isPointInsideMesh(Mesh mesh, double px, double py, double pz) {
        Objects.requireNonNull(mesh, "mesh");
        if (!(mesh instanceof TriangleMesh tm)) {
            return false;
        }

        float[] pts = tm.getPoints().toArray(null);
        int[] faces = tm.getFaces().toArray(null);
        if (pts == null || faces == null || faces.length < 6) return false;

        // Small deterministic jitter reduces edge/vertex coincidence problems.
        final double jy = 1e-6;
        final double jz = 2e-6;
        double ry = py + jy;
        double rz = pz + jz;

        int hits = 0;

        for (int i = 0; i + 5 < faces.length; i += 6) {
            int ia = faces[i] * 3;
            int ib = faces[i + 2] * 3;
            int ic = faces[i + 4] * 3;

            double ax = pts[ia];
            double ay = pts[ia + 1];
            double az = pts[ia + 2];

            double bx = pts[ib];
            double by = pts[ib + 1];
            double bz = pts[ib + 2];

            double cx = pts[ic];
            double cy = pts[ic + 1];
            double cz = pts[ic + 2];

            // Ray is +X: intersect the triangle with the ray (px,ry,rz) + t*(1,0,0), t>=0
            Double t = rayIntersectTrianglePlusX(px, ry, rz, ax, ay, az, bx, by, bz, cx, cy, cz);
            if (t != null && t >= 0.0) {
                hits++;
            }
        }

        return (hits & 1) == 1;
    }

    /**
     * Ray-triangle intersection for a ray pointing along +X.
     * Returns t such that intersection point is (px + t, py, pz), or null if no intersection.
     */
    private static Double rayIntersectTrianglePlusX(
            double px, double py, double pz,
            double ax, double ay, double az,
            double bx, double by, double bz,
            double cx, double cy, double cz
    ) {
        // Moeller-Trumbore with fixed ray direction (1,0,0)
        double dirx = 1.0, diry = 0.0, dirz = 0.0;

        double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;

        // pvec = dir x e2
        double pvx = diry * e2z - dirz * e2y;
        double pvy = dirz * e2x - dirx * e2z;
        double pvz = dirx * e2y - diry * e2x;

        double det = e1x * pvx + e1y * pvy + e1z * pvz;
        if (Math.abs(det) < 1e-12) return null;
        double invDet = 1.0 / det;

        // tvec = orig - a
        double tvx = px - ax, tvy = py - ay, tvz = pz - az;

        double u = (tvx * pvx + tvy * pvy + tvz * pvz) * invDet;
        if (u < 0.0 || u > 1.0) return null;

        // qvec = tvec x e1
        double qvx = tvy * e1z - tvz * e1y;
        double qvy = tvz * e1x - tvx * e1z;
        double qvz = tvx * e1y - tvy * e1x;

        double v = (dirx * qvx + diry * qvy + dirz * qvz) * invDet;
        if (v < 0.0 || u + v > 1.0) return null;

        double t = (e2x * qvx + e2y * qvy + e2z * qvz) * invDet;
        if (t < 0.0) return null;
        return t;
    }

    /**
     * Distance between point P and triangle ABC in 3D.
     * Implementation follows the algorithm from "Real-Time Collision Detection" (Christer Ericson).
     */
    static double pointTriangleDistance(
            double px, double py, double pz,
            double ax, double ay, double az,
            double bx, double by, double bz,
            double cx, double cy, double cz
    ) {
        // Compute vectors
        double abx = bx - ax, aby = by - ay, abz = bz - az;
        double acx = cx - ax, acy = cy - ay, acz = cz - az;
        double apx = px - ax, apy = py - ay, apz = pz - az;

        double d1 = abx * apx + aby * apy + abz * apz;
        double d2 = acx * apx + acy * apy + acz * apz;
        if (d1 <= 0.0 && d2 <= 0.0) {
            return dist(px, py, pz, ax, ay, az);
        }

        double bpx = px - bx, bpy = py - by, bpz = pz - bz;
        double d3 = abx * bpx + aby * bpy + abz * bpz;
        double d4 = acx * bpx + acy * bpy + acz * bpz;
        if (d3 >= 0.0 && d4 <= d3) {
            return dist(px, py, pz, bx, by, bz);
        }

        double vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
            double v = d1 / (d1 - d3);
            double qx = ax + v * abx;
            double qy = ay + v * aby;
            double qz = az + v * abz;
            return dist(px, py, pz, qx, qy, qz);
        }

        double cpx = px - cx, cpy = py - cy, cpz = pz - cz;
        double d5 = abx * cpx + aby * cpy + abz * cpz;
        double d6 = acx * cpx + acy * cpy + acz * cpz;
        if (d6 >= 0.0 && d5 <= d6) {
            return dist(px, py, pz, cx, cy, cz);
        }

        double vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
            double w = d2 / (d2 - d6);
            double qx = ax + w * acx;
            double qy = ay + w * acy;
            double qz = az + w * acz;
            return dist(px, py, pz, qx, qy, qz);
        }

        double va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
            double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            double qx = bx + w * (cx - bx);
            double qy = by + w * (cy - by);
            double qz = bz + w * (cz - bz);
            return dist(px, py, pz, qx, qy, qz);
        }

        // Inside face region. Compute distance to plane.
        double denom = 1.0 / (va + vb + vc);
        double v = vb * denom;
        double w = vc * denom;
        double qx = ax + abx * v + acx * w;
        double qy = ay + aby * v + acy * w;
        double qz = az + abz * v + acz * w;
        return dist(px, py, pz, qx, qy, qz);
    }

    private static double dist(double x1, double y1, double z1, double x2, double y2, double z2) {
        double dx = x1 - x2;
        double dy = y1 - y2;
        double dz = z1 - z2;
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
}
