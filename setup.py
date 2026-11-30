"""Include canonical configuration and evidence trees in installed packages."""
from pathlib import Path
from shutil import copytree
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        for name in ("configs", "evidence", "third_party"):
            copytree(Path(__file__).parent / name,
                     Path(self.build_lib) / "umi2robot/resources" / name, dirs_exist_ok=True)


setup(cmdclass={"build_py": BuildPy})
