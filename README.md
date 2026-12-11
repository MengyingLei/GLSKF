# Generalized Least Squares Kernelized Tensor Factorization (GLSKF)

*Pattern Recognition*, 180 (2026), 114342

[Journal article](https://doi.org/10.1016/j.patcog.2026.114342) · [arXiv](https://arxiv.org/abs/2412.07041) · [PDF with appendix](GLSKF.pdf)

GLSKF fills missing entries in a tensor by combining a smooth, low-rank CP component with a locally correlated residual. In the airplane image below, the global component recovers the broad shape and color of the aircraft, while the local component captures finer details such as lettering and edges.

<p align="center">
  <img src="illustration/example/airplane-completion.jpg" width="80%">
</p>

<p align="justify">
  <em>CPU reconstruction of a 512 × 512 RGB image with 90% missing entries. Both component views include the training mean for display.</em>
</p>

<p align="center">
  <img src="illustration/example/component_RM.png" width="80%">
</p>

<p align="justify">
  <em>Visualization of the global component 𝓜, local component 𝓡, and completed tensor 𝓨&#x0302 across different datasets under random missingness (RM): color image inpainting (90% RM), video completion (80% RM for Hall and 95% RM for Carphone), MRI completion (90% RM), and traffic speed imputation (70% RM).</em>
</p>

## Run the CPU demo

The example uses the image and observation mask included in the repository. In a Python environment, run

```bash
git clone https://github.com/MengyingLei/GLSKF.git
cd GLSKF
python -m pip install -r requirements.txt
python demo_image.py
```

<!-- The demo takes every fourth row and column of both the image and mask. It runs at 128 × 128 pixels with rank 8 and up to 20 iterations, prints PSNR in decibels, and saves the four-panel figure to `glskf-demo.png`. A run with Python 3.12, NumPy 2.3.5, and SciPy 1.17.0 reached 20.09 dB at iteration 20. To choose the output path, use `python demo_image.py --output my-result.png`. -->
For a quick demonstration, the image and mask are downsampled to 256 × 256 pixels by taking every second row and column. The demo uses a CP rank of 15 and a maximum of 20 iterations, reports PSNR (in dB), and saves the resulting four-panel figure to `glskf-demo.png`.

## Run the full image experiment

Install JupyterLab in the same environment and open the CPU notebook from the repository root.

```bash
python -m pip install jupyterlab
python -m jupyterlab GLSKF_sparse_cpu.ipynb.ipynb
```

Choose **Run All Cells**. The full experiment uses rank 20, seed 6, and up to 100 iterations. With `K0 = 60`, the first local-residual update is at iteration 61. The CPU solver can also be imported with `from glskf import GLSKF`. Its arguments and return order are documented in [glskf.py](glskf.py).

| Notebook | Backend | Computation of the local spatial covariance products |
| --- | --- | --- |
| [Sparse tapering_CPU](GLSKF_sparse_cpu.ipynb) | CPU, NumPy/SciPy | Multiplies by sparse, tapered spatial covariance matrices. |
| [Real FFT_CPU](GLSKF_fft_cpu.ipynb) | CPU, NumPy/SciPy | Precomputes the real FFT of each spatial Toeplitz kernel. |
| [Sparse_GPU](GLSKF_demo_sparse_gpu.ipynb) | GPU, CuPy | Multiplies by sparse, tapered spatial covariance matrices on the GPU. |
| [FFT_CuPy](GLSKF_fft_gpu.ipynb) | NVIDIA GPU, CuPy | Uses the real-FFT implementation on the GPU. Install CuPy for your CUDA environment using the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html). |

All implementations employ covariance tapering for the local component. The sparse implementations exploit the sparsity of the tapered covariance matrices, while the FFT-based implementations exploit their Toeplitz structure on regular grids to accelerate matrix–vector products.

## Read the inputs and outputs

- **Inputs.** The reference image and mask both have shape `(512, 512, 3)`. The mask variable `Omega` equals 1 at 78,291 observed entries and 0 at the remaining 708,141. Each color channel has its own mask. [Image](data/original/airplane.tiff) · [Mask](data/mask/img512_90RM.mat)
- **Completion.** The solver returns `X, Rtensor, Mtensor` in that order. `X` retains the observed values. At missing entries, `X = Mtensor + Rtensor - train_mean`, since both returned components include the same mean. For this image experiment, `train_mean` is the mean of the positive observed intensities.
- **PSNR.** At each iteration, the notebook clips the completion to the range from zero to the reference image maximum. It computes PSNR over the full image for each channel using that maximum as the peak, then averages the three PSNR values.

The paper also evaluates traffic speed, video, and MRI completion. The bundled dataset and the three notebooks above implement the RGB image experiment. The repository also includes a [Matérn covariance illustration](illustration/plot_cov_svd.ipynb) and [earlier implementations](backup/).

## Citation

```bibtex
@article{lei2026glskf,
  title={Generalized Least Squares Kernelized Tensor Factorization},
  author={Lei, Mengying and Sun, Lijun},
  journal={Pattern Recognition},
  volume={180},
  pages={114342},
  year={2026},
  doi={10.1016/j.patcog.2026.114342},
  url={https://doi.org/10.1016/j.patcog.2026.114342}
}
```

The code is available under the [MIT License](LICENSE).
