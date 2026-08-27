from setuptools import setup, find_packages

setup(
    name="guide-dog-device",
    version="2.0.0",
    description="导盲设备实时目标检测与导航系统 - 双目深度版",
    author="Development Team",
    packages=find_packages(where="."),
    package_dir={"": "."},
    install_requires=[
        "ultralytics>=8.0.0",
        "opencv-python>=4.8.0",
        "opencv-contrib-python>=4.8.0",
        "numpy>=1.24.0",
        "pyttsx3>=2.90",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "torchaudio>=2.0.0",
        "flask>=2.3.0",
        "pyserial>=3.5",
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        "websockets>=11.0.0",
        "pygame>=2.5.0",
        "pyaudio>=0.2.14",
        "sounddevice>=0.4.0",
        "pyyaml>=6.0",
        "pillow>=10.0.0",
        "matplotlib>=3.7.0",
        "scipy>=1.10.0",
        "requests>=2.28.0",
    ],
    entry_points={
        "console_scripts": [
            "guide-dog=main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
