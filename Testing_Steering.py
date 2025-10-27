import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import threading
import time

# Initialize deque for real-time plotting (stores last N values)
steering_values = deque(maxlen=100)  # Store only the last 100 values

# Create a plot for real-time visualization
plt.ion()  # Interactive mode on
fig, ax = plt.subplots()
line, = ax.plot([], [], 'r-', label="Steering Angle")

ax.set_xlim(0, 100)  # Show last 100 frames
ax.set_ylim(-1, 1)  # Assuming steering range [-1, 1]
ax.set_xlabel("Frame")
ax.set_ylabel("Steering Angle")
ax.legend()

def update_plot():
    while True:
        if len(steering_values) > 0:
            line.set_ydata(steering_values)
            line.set_xdata(range(len(steering_values)))
            ax.relim()
            ax.autoscale_view()
            plt.draw()
            plt.pause(0.1)

# Run the plot updater in a separate thread
plot_thread = threading.Thread(target=update_plot, daemon=True)
plot_thread.start()



import matplotlib.pyplot as plt
import numpy as np
import threading
from collections import deque
import time

class YourAgentClass:
    def __init__(self):
        """
        Initialize the agent and set up real-time plotting.
        """
        # Initialize deque for real-time plotting (stores last N values)
        self.steering_values = deque(maxlen=100)  # Stores last 100 steering values

        # Set up real-time plot
        self.fig, self.ax = plt.subplots()
        self.line, = self.ax.plot([], [], 'r-', label="Steering Angle")
        self.ax.set_xlim(0, 100)  # Show last 100 frames
        self.ax.set_ylim(-1, 1)  # Assuming steering range [-1, 1]
        self.ax.set_xlabel("Frame")
        self.ax.set_ylabel("Steering Angle")
        self.ax.legend()

        # Start a background thread to update the plot
        self.plot_thread = threading.Thread(target=self.update_plot, daemon=True)
        self.plot_thread.start()

    def update_plot(self):
        """ Continuously updates the Matplotlib plot in a separate thread """
        plt.ion()  # Interactive mode on
        while True:
            if len(self.steering_values) > 0:
                self.line.set_ydata(self.steering_values)
                self.line.set_xdata(range(len(self.steering_values)))
                self.ax.relim()
                self.ax.autoscale_view()
                plt.draw()
                plt.pause(0.1)  # Update every 0.1 seconds
            time.sleep(0.05)  # Prevent excessive CPU usage
