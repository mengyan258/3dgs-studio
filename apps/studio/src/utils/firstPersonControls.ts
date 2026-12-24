import * as THREE from "three";

const MOVE_KEYS = new Set([
  "KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "Space", "KeyC",
  "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "ShiftLeft", "ShiftRight",
]);
const PITCH_LIMIT = Math.PI / 2 - 0.01;

interface NavigationOptions {
  orbit?: boolean;
  onChange?: () => void;
}

/** Shared canvas input for first-person and orbit navigation. */
export class FirstPersonControls {
  readonly target = new THREE.Vector3();
  didDrag = false;

  private moveSpeed = 1.5;
  private active = true;
  private disposed = false;
  private keys = new Set<string>();
  private pointer: { id: number; startX: number; startY: number; x: number; y: number; pan: boolean } | null = null;
  private lastTime = performance.now();
  private forward = new THREE.Vector3();
  private right = new THREE.Vector3();
  private up = new THREE.Vector3();
  private movement = new THREE.Vector3();
  private previousTabIndex: number;
  private previousTouchAction: string;

  constructor(
    readonly object: THREE.Camera,
    readonly domElement: HTMLElement,
    target = new THREE.Vector3(),
    private readonly options: NavigationOptions = {},
  ) {
    this.target.copy(target);
    this.previousTabIndex = domElement.tabIndex;
    this.previousTouchAction = domElement.style.touchAction;
    domElement.tabIndex = 0;
    domElement.style.touchAction = "none";
    domElement.addEventListener("pointerdown", this.onPointerDown);
    domElement.addEventListener("pointermove", this.onPointerMove);
    domElement.addEventListener("pointerup", this.onPointerUp);
    domElement.addEventListener("pointercancel", this.onPointerCancel);
    domElement.addEventListener("lostpointercapture", this.onPointerCancel);
    domElement.addEventListener("contextmenu", this.onContextMenu);
    domElement.addEventListener("wheel", this.onWheel, { passive: false });
    domElement.addEventListener("keydown", this.onKeyDown);
    domElement.addEventListener("blur", this.stop);
    domElement.ownerDocument.addEventListener("keyup", this.onKeyUp);
    domElement.ownerDocument.defaultView?.addEventListener("blur", this.stop);
    this.update();
  }

  get enabled() { return this.active; }
  set enabled(value: boolean) {
    this.active = value;
    if (!value) this.stop();
  }

  setSceneRadius(radius: number) {
    if (Number.isFinite(radius) && radius > 0) this.moveSpeed = radius * 0.85;
  }

  frameSphere({ center, radius }: THREE.Sphere, direction: THREE.Vector3) {
    if (!(this.object instanceof THREE.PerspectiveCamera)) return;
    const aspect = this.domElement.clientHeight > 0 && this.domElement.clientWidth > 0
      ? this.domElement.clientWidth / this.domElement.clientHeight
      : this.object.aspect;
    const verticalHalfFov = THREE.MathUtils.degToRad(this.object.getEffectiveFOV() / 2);
    const horizontalHalfFov = Math.atan(Math.tan(verticalHalfFov) * aspect);
    const distance = (radius * 1.05) / Math.sin(Math.min(verticalHalfFov, horizontalHalfFov));
    this.stop();
    this.setSceneRadius(radius);
    this.target.copy(center);
    this.object.position.copy(direction).setLength(distance).add(center);
    this.update();
    this.options.onChange?.();
  }

  private translate() {
    this.object.position.add(this.movement);
    this.target.add(this.movement);
    this.options.onChange?.();
  }

  private getDirection() {
    this.forward.copy(this.target).sub(this.object.position);
    if (this.forward.lengthSq() === 0) this.object.getWorldDirection(this.forward);
    this.forward.normalize();
    this.up.copy(this.object.up).normalize();
  }

  /** Also used by programmatic view changes to clear any held keys or mouse drag. */
  stop = () => {
    this.keys.clear();
    const pointer = this.pointer;
    this.pointer = null;
    if (pointer && this.domElement.hasPointerCapture(pointer.id)) {
      this.domElement.releasePointerCapture(pointer.id);
    }
    this.lastTime = performance.now();
  };

  private onPointerDown = (event: PointerEvent) => {
    if (!this.enabled || this.pointer || (event.button !== 0 && event.button !== 2)) return;
    this.domElement.focus({ preventScroll: true });
    this.didDrag = false;
    this.pointer = {
      id: event.pointerId, startX: event.clientX, startY: event.clientY,
      x: event.clientX, y: event.clientY,
      pan: Boolean(this.options.orbit && (event.button === 2 || event.shiftKey)),
    };
    this.domElement.setPointerCapture(event.pointerId);
  };

  private onPointerMove = (event: PointerEvent) => {
    const pointer = this.pointer;
    if (!this.enabled || !pointer || event.pointerId !== pointer.id) return;
    if (!this.didDrag && Math.hypot(event.clientX - pointer.startX, event.clientY - pointer.startY) <= 4) return;
    this.didDrag = true;
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    this.getDirection();
    const distance = this.target.distanceTo(this.object.position) || this.moveSpeed;
    if (pointer.pan) {
      this.right.crossVectors(this.forward, this.up).normalize();
      this.movement.copy(this.right).multiplyScalar(-dx);
      this.right.crossVectors(this.right, this.forward);
      this.movement.addScaledVector(this.right, dy).multiplyScalar(distance * 0.0018);
      this.translate();
      return;
    }
    const lookSpeed = this.options.orbit ? 0.0055 : 0.003;
    this.forward.applyAxisAngle(this.up, -dx * lookSpeed);
    this.right.crossVectors(this.forward, this.up);
    if (this.right.lengthSq() < 1e-12) {
      this.right.set(1, 0, 0).applyQuaternion(this.object.quaternion);
    }
    this.right.normalize();
    const pitch = Math.asin(THREE.MathUtils.clamp(this.forward.dot(this.up), -1, 1));
    const nextPitch = THREE.MathUtils.clamp(pitch - dy * lookSpeed, -PITCH_LIMIT, PITCH_LIMIT);
    this.forward.applyAxisAngle(this.right, nextPitch - pitch).normalize();
    if (this.options.orbit) {
      this.object.position.copy(this.target).addScaledVector(this.forward, -distance);
    } else {
      this.target.copy(this.object.position).addScaledVector(this.forward, distance);
    }
    this.object.lookAt(this.target);
    this.options.onChange?.();
  };

  private onPointerUp = (event: PointerEvent) => {
    if (event.pointerId !== this.pointer?.id) return;
    const id = this.pointer.id;
    this.pointer = null;
    if (this.domElement.hasPointerCapture(id)) this.domElement.releasePointerCapture(id);
  };

  private onPointerCancel = (event: PointerEvent) => {
    if (event.pointerId === this.pointer?.id) this.stop();
  };

  private onContextMenu = (event: Event) => { if (this.enabled) event.preventDefault(); };

  private onWheel = (event: WheelEvent) => {
    if (!this.enabled || event.ctrlKey || event.metaKey) return;
    event.preventDefault();
    this.getDirection();
    const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? this.domElement.clientHeight : 1);
    const distance = -THREE.MathUtils.clamp(pixels, -500, 500) * 0.002 * this.moveSpeed;
    if (this.options.orbit) {
      const currentDistance = this.target.distanceTo(this.object.position);
      const nextDistance = Math.max(currentDistance - distance, this.moveSpeed * 0.004);
      this.object.position.copy(this.target).addScaledVector(this.forward, -nextDistance);
      this.options.onChange?.();
      return;
    }
    this.movement.copy(this.forward).multiplyScalar(distance);
    this.translate();
  };

  private onKeyDown = (event: KeyboardEvent) => {
    if (!this.enabled || event.ctrlKey || event.metaKey || event.altKey || !MOVE_KEYS.has(event.code)) return;
    event.preventDefault();
    this.keys.add(event.code);
  };

  private onKeyUp = (event: KeyboardEvent) => { this.keys.delete(event.code); };

  update(now = performance.now()) {
    if (this.disposed) return;
    const dt = THREE.MathUtils.clamp((now - this.lastTime) / 1000, 0, 0.1);
    this.lastTime = now;
    if (this.enabled && this.keys.size > 0) {
      this.getDirection();
      // Walk on the plane perpendicular to camera.up; Q/E provide explicit elevation.
      this.forward.addScaledVector(this.up, -this.forward.dot(this.up));
      if (this.forward.lengthSq() < 1e-12) {
        this.right.set(1, 0, 0).applyQuaternion(this.object.quaternion);
        this.forward.crossVectors(this.up, this.right);
      }
      this.forward.normalize();
      this.right.crossVectors(this.forward, this.up).normalize();
      this.movement.set(0, 0, 0);
      if (this.keys.has("KeyW") || this.keys.has("ArrowUp")) this.movement.add(this.forward);
      if (this.keys.has("KeyS") || this.keys.has("ArrowDown")) this.movement.sub(this.forward);
      if (this.keys.has("KeyD") || this.keys.has("ArrowRight")) this.movement.add(this.right);
      if (this.keys.has("KeyA") || this.keys.has("ArrowLeft")) this.movement.sub(this.right);
      if (this.keys.has("KeyE") || this.keys.has("Space")) this.movement.add(this.up);
      if (this.keys.has("KeyQ") || this.keys.has("KeyC")) this.movement.sub(this.up);
      const speed = this.moveSpeed * (this.keys.has("ShiftLeft") || this.keys.has("ShiftRight") ? 3 : 1);
      this.movement.normalize().multiplyScalar(speed * dt);
      if (this.movement.lengthSq() > 0) this.translate();
    }
    // Updating a target, including through presets, must never move the camera position.
    if (this.target.distanceToSquared(this.object.position) > 0) this.object.lookAt(this.target);
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.stop();
    const element = this.domElement;
    element.removeEventListener("pointerdown", this.onPointerDown);
    element.removeEventListener("pointermove", this.onPointerMove);
    element.removeEventListener("pointerup", this.onPointerUp);
    element.removeEventListener("pointercancel", this.onPointerCancel);
    element.removeEventListener("lostpointercapture", this.onPointerCancel);
    element.removeEventListener("contextmenu", this.onContextMenu);
    element.removeEventListener("wheel", this.onWheel);
    element.removeEventListener("keydown", this.onKeyDown);
    element.removeEventListener("blur", this.stop);
    element.ownerDocument.removeEventListener("keyup", this.onKeyUp);
    element.ownerDocument.defaultView?.removeEventListener("blur", this.stop);
    element.tabIndex = this.previousTabIndex;
    element.style.touchAction = this.previousTouchAction;
  }
}
