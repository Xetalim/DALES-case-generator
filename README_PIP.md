# Building and publishing

We use uv for dependency management, building, and publishing.

1. Choose a new version. PyPI does not allow an existing release version to be replaced:

   ```shell
   uv version --bump patch
   ```

   Use `minor`, `major`, or an explicit version instead of `patch` when appropriate.

2. Remove old artifacts and build the wheel and source distribution:

   ```shell
   rm -rf dist
   uv build
   ```

3. If you have a PyPI API token, publish the artifacts already built in `dist/`:

   ```shell
   uv publish
   ```

   Provide credentials using uv's supported authentication methods; do not put tokens in the repository.