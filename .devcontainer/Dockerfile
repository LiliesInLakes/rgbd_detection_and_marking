FROM ros:jazzy
ARG USERNAME=avni
ARG USER_UID=1000
ARG USER_GID=$USER_UID
ARG DEBIAN_FRONTEND=noninteractive

# Delete user if it exists in container (e.g Ubuntu Noble: ubuntu)
RUN if id -u $USER_UID ; then userdel `id -un $USER_UID` ; fi

# Create the user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# System and ROS packages
RUN apt-get update && apt-get upgrade -y && apt-get install -y \
    git cmake build-essential python3-pip \
    python3-colcon-common-extensions \
    ros-jazzy-rviz2 \
    ros-jazzy-ros-gz \
    ros-jazzy-joy \
    && rm -rf /var/lib/apt/lists/*

# Micro XRCE-DDS Agent
RUN git clone --depth 1 -b v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git /tmp/xrce \
    && cmake -S /tmp/xrce -B /tmp/xrce/build \
    && cmake --build /tmp/xrce/build -j2 \
    && cmake --install /tmp/xrce/build \
    && ldconfig \
    && rm -rf /tmp/xrce

# Shell setup for the user
RUN echo "source /opt/ros/jazzy/setup.bash" >> /home/$USERNAME/.bashrc \
    && echo 'export XDG_RUNTIME_DIR=/tmp/runtime-$USER; mkdir -p $XDG_RUNTIME_DIR && chmod 700 $XDG_RUNTIME_DIR' >> /home/$USERNAME/.bashrc

ENV SHELL=/bin/bash
USER $USERNAME
CMD ["/bin/bash"]