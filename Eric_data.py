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
    """Transform waypoints to be origin at ego_matrix and return 5 waypoints relative to frame 0 (t)."""
    if not measurements or len(measurements) < 1:
        return None

    origin = measurements[0]  # Frame at time t
    origin_matrix = np.array(origin['ego_matrix'])[:3]
    origin_translation = origin_matrix[:, 3:4]
    origin_rotation = origin_matrix[:, :3]

    waypoints = []
    for i in range(1, 6):  # Get t+1 to t+5
        if i < len(measurements):
            waypoint_matrix = np.array(measurements[i]['ego_matrix'])[:3, 3:4]
        else:
            waypoint_matrix = np.array(measurements[-1]['ego_matrix'])[:3, 3:4]  # pad with last available

        # Transform to ego frame
        relative_wp = origin_rotation.T @ (waypoint_matrix - origin_translation)
        waypoints.append(relative_wp[:2, 0])

    # Apply augmentation
    rotation_matrix = np.array([
        [np.cos(yaw_augmentation), -np.sin(yaw_augmentation)],
        [np.sin(yaw_augmentation),  np.cos(yaw_augmentation)]
    ])
    translation = np.array([[0.0], [y_augmentation]])

    waypoints_aug = [np.squeeze(rotation_matrix.T @ (np.expand_dims(wp, axis=1) - translation))
                     for wp in waypoints]

    return waypoints_aug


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
            rgb_dir = os.path.join(route_folder, "rgb")
            Seg_dir = os.path.join(route_folder, "semantics")
            
            if not os.path.exists(measurements_dir) or not os.path.exists(rgb_dir):
                continue
            
            gz_files = get_gz_files(measurements_dir)
            
            for i, gz_file in enumerate(gz_files):
                data = extract_json_from_gz(gz_file)
                file_name = os.path.basename(gz_file).split('.')[0]
                #image_path = os.path.join(rgb_dir, f"{file_name}.jpg")
                #sem_img_path = os.path.join(Seg_dir, f"{file_name}.png")
                
                # Extract relevant fields
                brake = 1 if data.get("brake") else 0
                Target_Point = data.get("target_point", [None, None])
                Target_Speed = data.get("target_speed")
                Speed = data.get("speed")
                Steering = data.get("steer")
                Throttle = data.get("throttle")
                
                # Load all measurements up to 3 indices ahead or the last available one
                future_files = gz_files[i:i+6]
                future_measurements = [extract_json_from_gz(f) for f in future_files]
                # Pad with the last available measurement if fewer than 6
                if len(future_measurements) < 6:
                    last_valid = future_measurements[-1] if future_measurements else data  # fallback to current frame
                    while len(future_measurements) < 6:
                        future_measurements.append(last_valid)
                
                # Extract augmentation parameters
                y_augmentation = 0 # data.get("augmentation_translation", 0.0)
                yaw_augmentation = 0 # data.get("augmentation_rotation", 0.0)

                waypoint_sequence = get_waypoints(future_measurements, y_augmentation, yaw_augmentation)
                
                if waypoint_sequence is not None:
                    waypoint_columns = []
                    for wp in waypoint_sequence:
                        waypoint_columns.extend([wp[0], wp[1]])  # Append X then Y
                else:
                    waypoint_columns = [None, None] * 5  # Pad with None if no waypoints
    
                data_rows.append([
                    scenario_name, route_name, file_name, brake, Target_Speed, Speed,
                    Target_Point[0], Target_Point[1], *waypoint_columns, Steering, Throttle
                ])
    
    return data_rows

# Base directory containing all scenario folders
data_dir = "/home/ali_carla/data" # "data"

# Extract dataset from all scenarios and routes
dataset = extract_data_from_all_scenarios(data_dir)

# Convert to DataFrame
df = pd.DataFrame(dataset, columns=["Scenario", "Route", "Name", "Brake", "Target_Speed", "Speed",
                                    "Target_Point_X", "Target_Point_Y", "WX1", "WY1", "WX2", "WY2", "WX3", "WY3", "WX4", "WY4", "WX5", "WY5", "Steering", "Throttle"])

# Save to Excel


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

excel_filename = "Erics_MPC_Data.xlsx"
df.to_excel(excel_filename, index=False)
print(f"Dataset saved to {excel_filename}")