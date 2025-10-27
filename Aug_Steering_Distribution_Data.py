import os
import json
import numpy as np
import gzip
import glob
import pandas as pd

seq_len = 0

def extract_json_from_gz(gz_file):
    """Extract and parse JSON from a .gz file."""
    with gzip.open(gz_file, 'rt', encoding='utf-8') as file:
        return json.load(file)

def get_subdirectories(base_directory):
    """Get all subdirectories inside a given directory."""
    return [os.path.join(base_directory, folder) for folder in os.listdir(base_directory) 
            if os.path.isdir(os.path.join(base_directory, folder))]

def get_gz_files(directory):
    """Get a sorted list of .gz files from the measurements folder."""
    return sorted(glob.glob(os.path.join(directory, "*.gz")))

def get_waypoints(measurements, y_augmentation=0.0, yaw_augmentation=0.0):
    """Transform waypoints to be origin at ego_matrix and return the 6th one (or last if not available)."""
    if not measurements:
        return None  # Handle empty measurements

    origin = measurements[0]
    origin_matrix = np.array(origin['ego_matrix'])[:3]
    origin_translation = origin_matrix[:, 3:4]
    origin_rotation = origin_matrix[:, :3]

    waypoints = []
    for index in range(seq_len, len(measurements)):
        waypoint = np.array(measurements[index]['ego_matrix'])[:3, 3:4]
        waypoint_ego_frame = origin_rotation.T @ (waypoint - origin_translation)
        waypoints.append(waypoint_ego_frame[:2, 0])

    if not waypoints:
        return None

    # Apply augmentation
    aug_yaw_rad = np.deg2rad(yaw_augmentation)
    rotation_matrix = np.array([[np.cos(aug_yaw_rad), -np.sin(aug_yaw_rad)], 
                                [np.sin(aug_yaw_rad), np.cos(aug_yaw_rad)]])
    translation = np.array([[0.0], [y_augmentation]])

    waypoints_aug = [np.squeeze(rotation_matrix.T @ (np.expand_dims(wp, axis=1) - translation)) 
                     for wp in waypoints]

    # Select the 3rd waypoint or the last one
    waypoint_index = min(3, len(waypoints_aug) - 1)
    return waypoints_aug[waypoint_index]

def extract_data_from_all_scenarios(base_directory):
    """Extract relevant data from all scenarios and their respective routes."""
    data_rows = []
    
    scenario_folders = get_subdirectories(base_directory)
    
    for scenario_folder in scenario_folders:
        scenario_name = os.path.basename(scenario_folder)
        route_folders = get_subdirectories(scenario_folder)
        print(f"Processing scenario: {scenario_name}")
        for route_folder in route_folders:
            route_name = os.path.basename(route_folder)
            measurements_dir = os.path.join(route_folder, "measurements")
            rgb_dir = os.path.join(route_folder, "rgb_augmented")
            
            if not os.path.exists(measurements_dir) or not os.path.exists(rgb_dir):
                continue
            
            gz_files = get_gz_files(measurements_dir)
            
            for i, gz_file in enumerate(gz_files):
                data = extract_json_from_gz(gz_file)
                file_name = os.path.basename(gz_file).split('.')[0]
       
                # Extract relevant fields
                brake = 1 if data.get("brake") else 0
                steer = data.get("steer", None)
                throttle = data.get("throttle", None)


                # Extract augmentation parameters
                yaw_augmentation = data.get("augmentation_rotation", 0.0)

                if np.random.rand() < 0.90:
                    steer = steer + yaw_augmentation

                data_rows.append([scenario_name, route_name, file_name, brake, steer, throttle])
    
    return data_rows

# Base directory containing all scenario folders
data_dir = "/home/ali_carla/data"

# Extract dataset from all scenarios and routes
dataset = extract_data_from_all_scenarios(data_dir)

# Convert to DataFrame
df = pd.DataFrame(dataset, columns=["Scenario", "Route", "Name", "Brake", "Steering", "Throttle"])

# Save to Excel
excel_filename = "Steering_Aug.xlsx"
df.to_excel(excel_filename, index=False)

# Print summary
print(f"Total scenarios processed: {df['Scenario'].nunique()}")
print(f"Total routes processed: {df['Route'].nunique()}")
print(f"Total files processed: {len(df)}")
if not df.empty:
    print(f"First scenario: {df['Scenario'].iloc[0]}")
    print(f"Last scenario: {df['Scenario'].iloc[-1]}")
    print(f"First route: {df['Route'].iloc[0]}")
    print(f"Last route: {df['Route'].iloc[-1]}")
    print(f"First file: {df['Name'].iloc[0]}")
    print(f"Last file: {df['Name'].iloc[-1]}")

print(f"Dataset saved to {excel_filename}")
