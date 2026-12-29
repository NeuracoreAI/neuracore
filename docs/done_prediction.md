# Predicting when a task is done

A policy can learn to say when the task is finished, so your control loop knows when to stop. You log a done flag while you record, add `DONE` to the outputs when you train, and read the done probability from each prediction.

Supported algorithms: **ACT**, **Pi0**, **Pi05**, **Diffusion Policy**, **CNNMLP** and **GR00T N1.6**.

## 1. Log the done flag

Call `nc.log_done` at every step of a recording: `0` while the task is running and `1` once it is complete.

```python
import neuracore as nc

nc.start_recording()
for t, (positions, image) in enumerate(episode):
    nc.log_joint_positions(positions=positions, timestamp=t)
    nc.log_rgb(name="top_camera", rgb=image, timestamp=t)
    nc.log_done(done=task_complete(), timestamp=t)
nc.stop_recording()
```

Log `1` for more than one frame at the end of the episode. Each episode then has several positive frames, which makes the done signal easier to learn.

## 2. Train with `DONE` as an output

Add `DataType.DONE` to the output embodiment description, next to at least one action output, such as joint target positions or gripper open amounts. The model must also have RGB images as an input.

```python
output_cross_embodiment_description = {
    robot_id: {
        DataType.JOINT_TARGET_POSITIONS: full_spec.get(DataType.JOINT_TARGET_POSITIONS, []),
        DataType.DONE: full_spec.get(DataType.DONE, []),
    }
}
```

The rest of the training setup is unchanged; see [Training](./training.md). The model trains a small classifier next to the action head. During training it reports `done_bce_loss`, `done_accuracy`, `done_precision` and `done_recall`.

The algorithm settings below control the classifier. For local training, set them like any other setting, for example `algorithm.done_use_proprio=true`. For cloud training, pass them in `algorithm_config`.

| Setting | Default | What it does |
|---|---|---|
| `done_loss_weight` | `0.1` | Weight of the done loss relative to the action loss. |
| `done_max_pos_weight` | `50.0` | Done frames are rare, so the loss weights them by `(1 - p) / p`, where `p` is the share of done frames in the dataset. This caps that weight. Raise it if `done_recall` stays low. Lower it if the model predicts done too early. |
| `done_use_proprio` | `true` for ACT and CNNMLP, `false` for the others | Also read the current joint positions and gripper opening, not only the images. Needs `JOINT_POSITIONS` or `PARALLEL_GRIPPER_OPEN_AMOUNTS` as an input; with images as the only input, set it to `false`. |
| `detach_done_encoder` | `false` | Stop the done loss from updating the image encoder, so done training cannot affect the actions. |
| `done_head_dim` | `128` | Hidden width of the classifier. |
| `done_head_dropout` | `0.5` | Dropout in the classifier. |

## 3. Read the done probability

Each prediction holds the probability, from 0 to 1, that the task is done at the current step. Stop when it passes a threshold.

```python
predictions = policy.predict(timeout=5)
done_probability = predictions[DataType.DONE]["done"].done[0, 0, 0].item()
if done_probability > 0.5:
    stop_robot()
```

Start with a threshold of 0.5. If the robot stops too early, raise the threshold, or require the probability to stay above it for several steps in a row.

A model trained without `DONE` makes no done prediction, and its outputs are the same as before.
