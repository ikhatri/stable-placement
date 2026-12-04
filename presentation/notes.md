## 1 · Slide 1
<!-- slide: slide-1 -->

---

## 2 · Don't Drop Grandmas Fine China
<!-- slide: slide-z7osbsrv -->

* Dropping the plate or knocking it against the objects is very suboptimal

---

## 3 · $\pi$ 0.5 + Classifier Based Guidance
<!-- slide: slide-i2uh29xy -->

* We adapt pi 0.5 using classifier based guidance to choose actions that result in stable placements by influencing the gradients during the flow matching/denoising step of the action head

---

## 4 · Resting Rigid Bodies
<!-- slide: slide-lqvo2vj0 -->

Resting rigid bodies provides a differentiable solver which creates a "score field" for stability, indicating which faces/orientations of the object are most stable

---

## 5 · With Stable Guidance
<!-- slide: slide-o74uhiwx-93c7 -->

* with guidance you can see the robot choose actions to tilt the plate before putting it down
* gripper gets in the way on the stove

---

## 6 · Unseen objects!
<!-- slide: slide-4p0dg5hz-93c7 -->

* Because our method is training free and only requires the mesh, it can generalize well to unseen objects

---

## 7 · Success!
<!-- slide: slide-ay315zjj-d4fb -->

* Metrics = task success & objects not falling over after placement

---

## 8 · Questions?
<!-- slide: slide-yc2c4t65-cdd3 -->
