# Progress Bar Class

```py
pyai.backend.ProgressBar(
    title,
    iterable,
    minimum_interval=0.01,
    bars=50,
    newline_close=True,
    estimate_interval=0.01,
    animation_interval=0.1,
    animation=default_animation
)
```

The `ProgressBar` class is used to decorate an iterable object with a progress bar that is printed to the console.
It allows the progress of a loop to be tracked, including a timer for the current time elapsed and for the estimated time to finish.

### Example
```py
import time
from pyai.backend import ProgressBar

for i in ProgressBar('Iteration', range(1000)):
    time.sleep(1e-4)

# Output while running:
#  /  Iteration -  62.3% [===============================>..................]  623/1000 - Time elapsed: 0.3s - Estimate time: 0.2s
# Output after running:
#  -  Iteration - 100.0% [==================================================] 1000/1000 - Time elapsed: 0.5s - Estimate time: 0.0s
```

### Arguments
- **title**: String. The title of the progress bar.
- **iterable**: Iterable to be wrapped with the progress bar.
- **minimum_interval**: Float. The minimum interval in seconds between progress bar updates.
- **bars**: Integer. The amount of bar characters used in the progress bar.
- **newline_close**: Boolean. Whether to close the progress bar with a newline character.
- **estimate_interval**: Float. The interval in seconds between estimate updates.
- **animation_interval**: Float. The interval in seconds between animation updates.
- **animation**: List containing all frames for the animation. All frames are strings to be looped through and displayed in turn, creating the effect of an animation. Default animation is a spinning wheel defined as `ProgressBar.default_animation = ['-', '\\', '|', '/', '-', '\\', '|', '/']`.

## `update` method
```py
ProgressBar.update(change=1)
```

Manually updates the progress bar with a specified change amount.

### Arguments
- **change**: Positive integer. The amount to increase the progress bar's position by.

## `display` method
```py
ProgressBar.display()
```

Prints the current progress bar and information.

## `close` method
```py
ProgressBar.close()
```

Disables the progress bar and prints the final display.