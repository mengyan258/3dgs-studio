import { Sphere, Vector3 } from "three";
import type { ColmapSparseSnapshot } from "../types";
import { getSampledPointSphere } from "./previewBounds";

export function getSparsePreviewSphere({
  positions,
  cameras,
}: Pick<ColmapSparseSnapshot, "positions" | "cameras">): Sphere {
  return getSampledPointSphere(Math.floor(positions.length / 3), (index, point) => {
    point.fromArray(positions, index * 3);
  }) ?? getSampledPointSphere(cameras.length, (index, point) => {
    point.fromArray(cameras[index].position);
  }) ?? new Sphere(new Vector3(), 3);
}
