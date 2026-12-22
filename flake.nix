{
  description = "collision-avoidance-assist development shell";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "aarch64-darwin"
        "x86_64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          # PyTorch wheels track PyPI faster than nixpkgs, so Python packages come from uv.lock.
          packages = [
            pkgs.python312
            pkgs.ruff
            pkgs.uv
          ];

          env = {
            UV_PYTHON = "${pkgs.python312}/bin/python3.12";
            UV_PYTHON_DOWNLOADS = "never";
          };

          shellHook = ''
            root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
            uv sync --locked --quiet --project "$root" && source "$root/.venv/bin/activate"
          '';
        };
      });
    };
}
