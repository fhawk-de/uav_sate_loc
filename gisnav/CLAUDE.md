# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

GISNav is a ROS 2 package for map-based visual navigation for airborne drones in simulation environments. It provides precise global positioning by comparing nadir-facing camera frames to maps retrieved from an onboard GIS system.

**Warning**: This software is for simulation only and should NOT be used for real drone flights.

## Common Development Commands

### Building and Installation
```bash
# Install GISNav CLI (gnc - Docker Compose wrapper)
make install

# Build the project (creates Debian package)
make build

# Create distribution package
make dist

# Run GISNav locally (default protocol: nmea)
make dev

# Run with specific protocol (nmea or ubx)
make dev PROTOCOL=ubx
```

### Testing
```bash
# Run unit tests
make test-unit

# Run launch tests
make test-launch

# Run SITL simulation tests (PX4)
make test-sitl

# Run static analysis (pre-commit hooks)
make test-static
# or
make lint
```

### Code Quality
```bash
# Format code (runs pre-commit on all files)
make format

# Check code quality (lint + test)
make check
```

### Docker/SITL Simulation
```bash
# Build Docker images with dependencies
gnc build px4 gisnav --with-dependencies

# Create containers
gnc create px4 gisnav

# Start services (and stop autoheal)
gnc start px4 gisnav && gnc stop autoheal

# Stop all services
gnc stop
```

### Documentation
```bash
# Build documentation
make docs

# Preview documentation
make docs preview

# Run documentation dev server
make docs dev
```

## Architecture

### Core ROS 2 Nodes (gisnav/core/)
The system uses a modular node-based architecture:

- **GISNode** (`gis_node`): Retrieves orthoimages from onboard GIS server
- **BBoxNode** (`bbox_node`): Computes field-of-view bounding boxes
- **StereoNode** (`stereo_node`): Performs keypoint detection and matching
- **PoseNode** (`pose_node`): Estimates camera pose from matched keypoints
- **TwistNode** (`twist_node`): Computes velocity estimates

### Extension Nodes (gisnav/extensions/)
Protocol-specific output nodes:

- **NMEANode** (`nmea_node`): Outputs NMEA GPS sentences
- **UORBNode** (`uorb_node`): Sends uORB messages to PX4 via micro-ROS agent
- **UBXNode** (`ubx_node`): Outputs UBLox binary protocol messages
- **WFSTNode** (`wfst_node`): Web Feature Service Transactional interface
- **MockGPSNode**: Base class for GPS output nodes

### Key Design Patterns

**Node Execution**:
- Most nodes use `SingleThreadedExecutor`
- `PoseNode`, `TwistNode`, `UORBNode`, and `NMEANode` use `MultiThreadedExecutor` to prevent TF buffer delays during heavy CPU processing

**ROS Namespace**: All nodes run under the `gisnav` namespace (defined in `constants.py`)

**Entry Points**: Defined in `setup.py` as console scripts (e.g., `gis_node`, `pose_node`, etc.)

**Launch Files**:
- `base.launch.py`: Base launch configuration
- `local.launch.py`: Local development launch
- `container.launch.py`: Container-based launch
- `launch/params/`: YAML parameter files

### Docker Architecture
The system uses multi-container Docker Compose setup:

- **Service composition**: `docker-compose.yaml` with multiple extension files for GPU, networking, volumes, etc.
- **Autopilot support**: PX4 and ArduPilot SITL simulation
- **GIS backend**: PostgreSQL with PostGIS, GeoServer/MapServer
- **Visualization**: QGroundControl, RViz, Gazebo

## Testing

### Test Structure
```
test/
├── unit/          # Unit tests (unittest)
├── launch/        # ROS launch tests
└── sitl/          # SITL simulation tests
```

### Running Specific Tests
```bash
# Single unit test
python3 -m unittest ros/gisnav/test/unit/test_*.py

# Launch test
launch_test ros/gisnav/test/launch/test_default_launch.py

# SITL test with specific autopilot
python ros/gisnav/test/sitl/test_sitl.py px4
```

## Code Quality Tools

Pre-commit hooks enforce code quality:
- **mypy**: Type checking
- **black**: Code formatting (max line length: 88)
- **isort**: Import sorting (black profile)
- **flake8**: Linting (ignore E203)
- **autoflake**: Remove unused imports
- **vulture**: Detect dead code (min confidence: 100)
- **bandit**: Security analysis (high severity only)

## Development Workflow

1. **Local Development**:
   ```bash
   ros2 launch gisnav local.launch.py protocol:=nmea
   ```

2. **Docker Development**:
   - Use `gnc` CLI to manage Docker Compose services
   - First run downloads Gazebo models and transfers files (slow)
   - QGroundControl connects automatically to simulation

3. **GPS Failure Simulation**:
   - In MAVLink shell: `failure gps off`
   - Check mock GPS: `listener sensor_gps`

## Important Implementation Details

- **Deep Learning**: Uses PyTorch + Kornia (0.7.2 for LightGlue/DISK)
- **Coordinate Transforms**: Uses `tf_transformations` and `transforms3d`
- **Image Processing**: OpenCV (headless in production)
- **GIS Operations**: Shapely, PyProj, OWSLib
- **Camera calibration**: Uses `sensor_msgs/CameraInfo` K matrix
- **Error model**: Covariance matrices defined in `core/_shared.py`

## Package Structure
```
gisnav/
├── ros/gisnav/              # Main ROS 2 package
│   ├── gisnav/              # Python package
│   │   ├── core/            # Core nodes
│   │   ├── extensions/      # Protocol extensions
│   │   ├── constants.py     # ROS names/config
│   │   ├── _decorators.py   # Utility decorators
│   │   └── _transformations.py  # Transform utilities
│   ├── launch/              # Launch files
│   ├── test/                # Tests
│   └── setup.py             # Package setup
├── docker/                  # Docker services
├── debian/gisnav/           # Debian packaging
└── docs/                    # Documentation (Sphinx + VitePress)
```
