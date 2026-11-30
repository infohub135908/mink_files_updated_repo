# Mission A environment

- Platform: Windows 11 10.0.26200-SP0
- Python: 3.14.6
- CPU: Intel Core i7-10700, 8 cores / 16 logical CPUs
- Physical memory: 8,322,273,280 bytes
- Profiling dependencies present: `psutil`; NumPy was available but not adopted because the standard-library `array` gives the required fixed-width portable representation.

Each result was run in a separately launched Python process. Available system RAM was captured at run start in each raw JSON rather than treated as stable: it ranged from 789 MB to 918 MB in these measurements. No GPU execution, Microcore access, GPT-Nano access, or GQA/model-architecture change occurred.
