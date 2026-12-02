

## Tutorial

In the tutorial, we provide code examples on our key features.

Before start, please ensure you have an account at [neuracore.com](https://www.neuracore.com/)

### Connect to a Robot

```python
import neuracore as nc

# Remember to login first
# This will save your API key locally
nc.login()

# Connect to a robot with URDF
nc.connect_robot(
    robot_name="MyRobot", 
    urdf_path="/path/to/robot.urdf",
    overwrite=False  # Set to True to overwrite existing robot config
)

# Or connect using MuJoCo MJCF
nc.connect_robot(
    robot_name="MyRobot", 
    mjcf_path="/path/to/robot.xml"
)
```

#### Update Robot Name
```python
    nc.connect_robot(
        robot_name=old_robot_name,
        urdf_path="/path/to/robot.urdf",
        overwrite=False,
    )

    nc.update_robot_name(
        robot_key=old_robot_name,
        new_robot_name=new_robot_name,
        shared=False,
    )
```
### Data Collection and Logging

#### Basic Data Logging

```python
import time

# Create a dataset for recording
nc.create_dataset(
    name="My Robot Dataset",
    description="Example dataset with multiple data types"
)

# Start recording
nc.start_recording()

# Log various data types with timestamps
t = time.time()
nc.log_joint_positions(positions={'joint1': 0.5, 'joint2': -0.3}, timestamp=t)
nc.log_joint_velocities(velocities={'joint1': 0.1, 'joint2': -0.05}, timestamp=t)
nc.log_joint_target_positions(target_positions={'joint1': 0.6, 'joint2': -0.2}, timestamp=t)

# Log camera data
nc.log_rgb(name="top_camera", rgb=image_array, timestamp=t)

# Log language instructions
nc.log_language(
    name="instruction",
    language="Pick up the red cube",
    timestamp=t,
)

# Log custom data
custom_sensor_data = np.array([1.2, 3.4, 5.6])
nc.log_custom_1d("force_sensor", custom_sensor_data, timestamp=t)

# Stop recording
nc.stop_recording()
```

A `timestamp` is float seconds. The SDK rounds it to whole microseconds.
Stored and synchronized data keeps that integer in `timestamp_us` beside
`timestamp`, which is the same instant in seconds.

To tag a recording when it stops, give the tag names to `nc.stop_recording`:

```python
nc.stop_recording(tags=["good-run", "Pick And Place"])
```

The SDK normalizes each name like `recording.add_tag` does: it removes outer
white space, makes the name lower case and changes each run of white space to a
hyphen. A name that is given twice gives one tag. A name that is not valid
(empty, longer than 50 characters, or with a comma or control character) raises
`ValueError`, and the recording does not stop. The tags are also added to a
recording that was made offline. QA tags cannot be given this way.

#### Live Data Streaming Control

Data logs from your robot are automatically streamed to the web dashboard in real time for visualization and monitoring. You can stop this default behavior by calling:

```python
# Stop live data streaming to save bandwidth. Does not affect recording
nc.stop_live_data(robot_name="MyRobot", instance=0)
```

### Dataset Access and Visualization

```python
# Load a dataset
dataset = nc.get_dataset("My Robot Dataset")

# Synchronize data types at a specific frequency
from neuracore_types import DataType

data_types_to_synchronize = [
    DataType.JOINT_POSITIONS, 
    DataType.RGB_IMAGES,
    DataType.LANGUAGES]

cross_embodiment_description: CrossEmbodimentDescription = {}
robot_ids_dataset = dataset.robot_ids
for robot_id in robot_ids_dataset:
    data_type_to_names = dataset.get_full_embodiment_description(robot_id)
    cross_embodiment_description[robot_id] = {
        data_type: {
            i: name for i, name in enumerate(data_type_to_names[data_type])
        }
        for data_type in data_types_to_synchronize
    }

synced_dataset = dataset.synchronize(
    frequency=1,
    cross_embodiment_description=cross_embodiment_description,
)

print(f"Dataset has {len(synced_dataset)} episodes")

# Access synchronized data
for episode in synced_dataset[:5]:  # First 5 episodes
    for step in episode:
        step = cast(SynchronizedPoint, step)
        joint_pos = step[DataType.JOINT_POSITIONS]
        rgb_images = step[DataType.RGB_IMAGES]
        language = step[DataType.LANGUAGES]
        # Process your data
```

### Model Inference
The model inference can be done either on the local computer or remotely on the cloud.
#### Local Model Inference

```python
from typing import cast
import torch
from neuracore_types import BatchedJointData, EmbodimentDescription, DataType

# Specification of the order that will be fed into the model
INPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_POSITIONS: {
        0: "joint1",
        1: "joint2",
    },
    DataType.RGB_IMAGES: {
        0: "top_camera",
    },
}

OUTPUT_EMBODIMENT_DESCRIPTION: EmbodimentDescription = {
    DataType.JOINT_TARGET_POSITIONS: {
        0: "joint1",
        1: "joint2",
    },
}
# Load a trained model locally
policy = nc.policy(
    train_run_name="MyTrainingJob",
    input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
    output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION,
)

# Or load from file path
# policy = nc.policy(model_file="/path/to/model.nc.zip")

# Set specific checkpoint indexed by epochs(optional, defaults to last epoch)
policy.set_checkpoint(epoch=-1)
# Log input data
nc.log_joint_positions(positions={'joint1': 0.5, 'joint2': -0.3}, timestamp=t)
nc.log_rgb(name="top_camera", rgb=image_array, timestamp=t)

# Predict actions
predictions = policy.predict(timeout=5)
joint_target_positions = cast(
    dict[str, BatchedJointData],
    predictions[DataType.JOINT_TARGET_POSITIONS],
)

# Concatenate joint targets and convert to numpy
joint_names = [
    OUTPUT_EMBODIMENT_DESCRIPTION[DataType.JOINT_TARGET_POSITIONS][i]
    for i in sorted(OUTPUT_EMBODIMENT_DESCRIPTION[DataType.JOINT_TARGET_POSITIONS])
]
batched_action = (
    torch.cat(
        [joint_target_positions[name].value for name in joint_names],
        dim=2,
    )
    .cpu()
    .numpy()
)

# Get first batch: (horizon, num_joints)
actions = batched_action[0]
```

#### Remote Model Inference

```python
# Connect to a remote endpoint on the cloud
try:
    policy = nc.policy_remote_server("MyEndpointName")
    predictions = policy.predict(timeout=5)
    # Process predictions...
except nc.EndpointError:
    print("Endpoint not available. Please start it at neuracore.com/dashboard/endpoints")
```

#### Local Server Deployment

```python
# Start a local policy server on this machine
policy = nc.policy_local_server(
    train_run_name="MyTrainingJob",
    host="0.0.0.0",
    input_embodiment_description=INPUT_EMBODIMENT_DESCRIPTION,
    output_embodiment_description=OUTPUT_EMBODIMENT_DESCRIPTION)

# On another machine, connect to that server by address
policy = nc.policy_remote_server(
    base_url="http://192.168.1.10:8080",
    cache_observation_history=True,
)
predictions = policy.predict(timeout=5)
```

#### Realtime overlapping-chunk execution

For continuous robot control where inference latency matters, use
`nc.policy_realtime` so the next chunk is generated in the background while
actions stream from the current chunk. Modes: `"rtc"` (diffusion/flow guided
sampling) or `"temporal_ensemble"` (unguided predict + merge).

```python
from neuracore.ml import RTCConfig

policy = nc.policy_realtime(
    train_run_name="MyTrainingJob",
    mode="rtc",
    config=RTCConfig(inference_delay=4, execution_horizon=16),
    control_hz=50.0,
)
policy.start()
policy.get_action()  # seed obs from Neuracore streams (or pass SynchronizedPoint)
assert policy.wait_for_first_chunk(timeout=30.0)
action = policy.get_action()  # one action per control tick; non-blocking
policy.stop()
```

Full guide: [realtime_chunking.md](realtime_chunking.md). Example:
[`examples/example_realtime_chunking_vx300s.py`](../examples/example_realtime_chunking_vx300s.py).
