package algorithm;

import javafx.scene.shape.Cylinder;
import util.Vector3D;

// VisualizationUtils provides utility functions for 3D visualization tasks
public class VisualizationUtils {
    public static double clamp(double v, double min, double max) {
        return Math.max(min, Math.min(max, v));
    }

    public static Cylinder createLine(Vector3D p1, Vector3D p2, double radius) {
        Vector3D diff = new Vector3D(p2.getX() - p1.getX(), p2.getY() - p1.getY(), p2.getZ() - p1.getZ());
        double height = Math.sqrt(diff.getX() * diff.getX() + diff.getY() * diff.getY() + diff.getZ() * diff.getZ());

        Vector3D mid = new Vector3D((p1.getX() + p2.getX()) / 2, (p1.getY() + p2.getY()) / 2, (p1.getZ() + p2.getZ()) / 2);

        Cylinder cylinder = new Cylinder(radius, height);
        cylinder.setTranslateX(mid.getX());
        cylinder.setTranslateY(mid.getY());
        cylinder.setTranslateZ(mid.getZ());

        Vector3D yAxis = new Vector3D(0, 1, 0);
        Vector3D axis = yAxis.crossProduct(diff);
        double angle = Math.acos(yAxis.dotProduct(diff) / height);
        angle = Math.toDegrees(angle);

        cylinder.setRotationAxis(new javafx.geometry.Point3D(axis.getX(), axis.getY(), axis.getZ()));
        cylinder.setRotate(angle);

        return cylinder;
    }
}

