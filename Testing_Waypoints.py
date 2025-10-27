import os
import json
import numpy as np
import gzip
import matplotlib.pyplot as plt


seq_len = 1


def extract_json_from_gz(gz_file):
    """Extract and parse JSON from a .gz file."""
    with gzip.open(gz_file, 'rt', encoding='utf-8') as file:
        return json.load(file)

def load_measurements(sample_dir):
    """Load all measurement JSON files from the given directory."""
    measurements = []
    for file_name in sorted(os.listdir(sample_dir)):
        if file_name.endswith(".json.gz"):
            file_path = os.path.join(sample_dir, file_name)
            data = extract_json_from_gz(file_path)
            measurements.append(data)
    return measurements


def get_waypoints(measurements, y_augmentation=0.0, yaw_augmentation=0.0):
    """transform waypoints to be origin at ego_matrix"""
    origin = measurements[0]
    origin_matrix = np.array(origin['ego_matrix'])[:3]
    origin_translation = origin_matrix[:, 3:4]
    origin_rotation = origin_matrix[:, :3]

    waypoints = []
    for index in range(seq_len, len(measurements)):
        waypoint = np.array(measurements[index]['ego_matrix'])[:3, 3:4]
        waypoint_ego_frame = origin_rotation.T @ (waypoint - origin_translation)
        # Drop the height dimension because we predict waypoints in BEV
        waypoints.append(waypoint_ego_frame[:2, 0])

    # Data augmentation
    waypoints_aug = []
    aug_yaw_rad = np.deg2rad(yaw_augmentation)
    rotation_matrix = np.array([[np.cos(aug_yaw_rad), -np.sin(aug_yaw_rad)], [np.sin(aug_yaw_rad),
                                                                                np.cos(aug_yaw_rad)]])

    translation = np.array([[0.0], [y_augmentation]])
    for waypoint in waypoints:
        pos = np.expand_dims(waypoint, axis=1)
        waypoint_aug = rotation_matrix.T @ (pos - translation)
        waypoints_aug.append(np.squeeze(waypoint_aug))

    return waypoints_aug


def plot_waypoints(waypoints):
    """Plot the generated waypoints."""
    waypoints = np.array(waypoints)
    plt.figure(figsize=(8, 6))
    plt.plot(waypoints[:, 0], waypoints[:, 1], 'bo-', label='Waypoints')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Waypoints Visualization')
    plt.legend()
    plt.grid()
    plt.show()

# Define the test directory containing the sample measurements
test_dir = "measurements"


# Load the measurements
measurements = load_measurements(test_dir)

# Extract augmentation parameters from the first measurement
if measurements:
    y_augmentation = measurements[0].get("augmentation_translation", 0.0)
    yaw_augmentation = measurements[0].get("augmentation_rotation", 0.0)
    
    waypoints = get_waypoints(measurements, y_augmentation, yaw_augmentation)
    
    # Print the waypoints
    print("Generated Waypoints:")
    i = 0
    for wp in waypoints:
        print(f" {wp}, {i}")
        i = i+1
        

    plot_waypoints(waypoints)
else:
    print("No measurements found in the directory.")
