{
  description = "MuJoCo ROS2 interface for Mobile ALOHA Teleoperation";

  inputs = {
    nix-ros-overlay.url = "github:lopsided98/nix-ros-overlay/master";
    nixpkgs.follows = "nix-ros-overlay/nixpkgs";  # ! IMPORTANT 
    nixgl.url = "github:nix-community/nixGL";
  };

  outputs = { self, nixpkgs, nix-ros-overlay, nixgl }:
    let
      system = "x86_64-linux";
      
      overlays = [
        nix-ros-overlay.overlays.default
        nixgl.overlay
      ];
      
      pkgs = import nixpkgs {
        inherit system overlays;
      };

      rospkgs = pkgs.rosPackages.humble;
      rosPackages = with rospkgs; [
        rclcpp
        rclpy
        ros-core
        ament-cmake-core

        std-msgs
        sensor-msgs
        cv-bridge

        joy
        # keyboard-handler
        key-teleop
        # rqt-image-view
      ];
      
    in
      {
        devShells.${system} = {
          default = pkgs.mkShell {
            packages = [
              pkgs.colcon

              # ... other non-ROS packages
              pkgs.eigen
              pkgs.pinocchio

              # Python 3.12 + packages for LeRobot recording scripts
              (pkgs.python312.withPackages (ps: [
                ps.pyarrow
                ps.imageio
                ps.numpy
              ]))
              pkgs.ffmpeg

              (rospkgs.buildEnv {
                paths = rosPackages;
              })
            ];
          };

          sim = pkgs.mkShell {
            shellHook = ''
              alias start_sim="nixGLIntel ./mobile_aloha_teleop"
              export PS1="(sim) $PS1"
            '';

            packages = [
              pkgs.mujoco 
              pkgs.glfw
              pkgs.nixgl.nixGLIntel
              (rospkgs.buildEnv {
                paths = rosPackages;
              })
            ];
          };
        };
      };

  nixConfig = {
    bash-prompt-prefix = "\\[\\e[38;5;12m\\](nix)\\[\\e[38;5;220m\\] ";

    extra-substituters = [
      "https://ros.cachix.org"
      "https://nix-community.cachix.org"
    ];
    
    extra-trusted-public-keys = [
      "ros.cachix.org-1:dSyZxI8geDCJrwgvCOHDoAfOm5sV1wCPjBkKL+38Rvo="
      "nix-community.cachix.org-1:mB9FSh9qf2dCimDSUo8Zy7bkq5CX+/rkCWyvRCYg3Fs="
    ];
  };
}