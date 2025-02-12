[source](https://www.youtube.com/watch?v=pwV8K9wXY2E&ab_channel=ValerioVelardo-TheSoundofAI)

# Sound Representation

### Raw Audio, Time Domain Representation

![Screenshot 2025-02-11 at 9 53 00 PM|100](https://github.com/user-attachments/assets/20a101b3-d612-4b94-9392-b3bce7cabcf7)

Figure 2. from [WaveNet](https://arxiv.org/pdf/1609.03499)


**Challenges:**
- At CD quality, 1 second of audio contains 44.1k samples. 
- It is difficult to capture long-range dependencies:
	- Pitch, Melody, Rhythm, Timbre, Structure, Harmony, Attack, Decay etc.
- Computationally expensive.
- Generation is *slow*.


### Spectrograms, Time-Frequency Domain

- A much more lightweight compact audio representation.
- Adds a preprocessing step using the Short Time Fourier Transform: 
raw audio $=STFT\Rightarrow$ spectrogram
- Train the model on spectrograms.
- Model generates spectrograms.
- Post-processing using Inverse STFT:
Spectrogram $=ISTFT\Rightarrow$ raw audio

Flavours of Spectrogram Generation
- Vanilla spectrogram
- Log-amplitude spectrogram
- Log frequency spectrogram
- Mel spectrograms

*Advantages*:
- Temporal axis is more compact that classic waveform.
- Capture longer-time dependencies.
- Computationally lighter than raw audio.

**Challenges:**
- More difficult to capture local patterns (audio fidelity).
- Phase reconstruction can be problematic.

---
# Deep Learning Architectures for Sound Generation

- Generative Adversarial Network (GAN)
- Autoencoder
- Variational Autoencoder (VAE)
- VQ-VAE (used by openai for jukebox and song generation)
- ...

### Inputs for generation

Conditioning
- Semantic information

![Screenshot 2025-02-11 at 9 59 30 PM|100](https://github.com/user-attachments/assets/891e5ede-ba99-4522-9b81-fea753ea49d2)

Autonomous
- No input, fully generative

![Screenshot 2025-02-11 at 10 00 40 PM|100](https://github.com/user-attachments/assets/c1b06c67-9adc-4aa8-a4b9-c36109e8c710)


Continuation
- Seed input, model continues the seed.

![Screenshot 2025-02-11 at 10 01 11 PM|100](https://github.com/user-attachments/assets/fed051f9-8d31-40cf-9580-79d374d9ad58)

# Autoencoders

[source](https://www.youtube.com/watch?v=xwrzh4e8DLs&ab_channel=ValerioVelardo-TheSoundofAI)

*Unsupervised* learning algorithm. Great at *Representation Learning* (Learning patterns, structures in data)

Create an architecture with a *bottleneck*, which ensures a *lower-dimensional*(compressed) representation of the original data.


![Screenshot 2025-02-11 at 10 01 57 PM|200](https://github.com/user-attachments/assets/956252bf-60bb-4021-a6cf-049297f599a6)


Autoencoder = Encoder + Decoder

**Encoder**: Compresses data into *lower dimensional representation* (latent space)
- Condition: Data must have dependencies across dimensions, if dimensions are all independent, it is impossible to learn lower-dimensional representation.
- PCA(Principal Component Analysis) vs Encoders: PCA learns linear relationships while encoders can learn *non-linear* relationships.

![Screenshot 2025-02-11 at 10 03 07 PM|100](https://github.com/user-attachments/assets/05fbd213-56a9-4631-929e-7e729558a097)


- Encoder = PCA if it uses linear activation function (identity function, returns the input as the output).

**Decoder**: Decompress *representation* back to original domain.

### Training an Autoencoder

Models trained using backpropagation, with the goal of minimizing reconstruction error


$$
E(x,\hat{x})
$$

where $x$ is the original data and $\hat{x}$ is the reconstructed data i.e. the difference between the original data and the output of the decoder.

RMS used to identify the error.

### Ideal Autoencoder

- $\color{blue}{\text{Sensitive}}$ enough to input data to reconstruct it
	- Error calculation will be as sensitive as possible.
- $\color{orange}{\text{Insensitive}}$ enough to input data to **not** overfit it.
	- Regularization term will help avoid overfitting.

$$
\color{blue}{E(x,\hat{x})} \color{white}+\color{orange}\text{regularization}
$$

### Deep Autoencoder

![Screenshot 2025-02-11 at 10 04 36 PM](https://github.com/user-attachments/assets/b4936f59-aec2-43eb-8843-cc1766882933)

- Multiple Layers
- Layer by layer reduce the dimensionality of the representation in the encoder.

### Deep Convolutional Autoencoder

Each layer of DCAE:
- Similar architecture to normal AE.
- Convolutional layers.
- **Encoder:** Convolution + Leaky Relu + Batch.
	- convolution downsamples/compresses data.
- **Decoder:** Convolution *transpose* + Leaky Relu + Batch Normalization.
	- convolution transpose upsamples/restores data.


### The Point of Compressing/Decompressing Data

The latent space keeps the most important attributes of the input data. We can leverage the latent space to perform several interesting tasks.
- **Generation**
- Denoising
- Anomaly detection
- ...

### Generation with AEs

![Screenshot 2025-02-11 at 10 05 16 PM](https://github.com/user-attachments/assets/ad2dc9f7-a377-4e19-bbea-0b740be889fd)

Inputs compressed/encoded down to point in a 2D latent space, decoder takes the points and hopefully reconstructs the same thing.

Cut out the input/encoding layers, sample a new point in the latent space, hopefully the decoder generates a spectrogram that makes sense.

![Screenshot 2025-02-11 at 10 05 45 PM](https://github.com/user-attachments/assets/3df45ab7-b432-450c-8765-a4e86c2838c0)



### Issues with Vanilla Autoencoder
- Latent space plot isn't symmetrical around the origin.
- Some labels are represented over small areas, others over large ones.
- Discontinuities in the latent space

### From Vanilla AE to Variational AE

- Modify Encoder Component
- Modify Loss function

### Encoder Mapping: AE vs VAE

Autoencoder:
- Map sample to a point in latent space 
Variational Autoencoder:
- Map sample to a multivariate normal distribution in latent space


### Improving the Encoder

Multivariant Normal/Gaussian Distribution


<img width="634" alt="Screenshot 2025-02-12 at 12 28 53 PM" src="https://github.com/user-attachments/assets/b1cd97ce-8dad-4ca8-8748-02b2c10e17c0" />


Formalization:

$$
f(x_{1},\dots,x_{k})= \frac{e^{ -1/2 (\vec{x}-\vec{\mu})^T\Sigma^{-1}(\vec{x}-\vec{\mu})}}{\sqrt{ (2\pi)^k\lvert \Sigma \rvert  }}
$$

Where,

$$
(\vec{x}-\vec{\mu})^T\Sigma^{-1}(\vec{x}-\vec{\mu})
$$

is proportional to the *Mahalanobis* distance: Distance between $x$ and $\mu$. 

For bivariate normal dist, mean & covariance matrix:

$$
\vec{\mu}=\begin{pmatrix}
\mu_{x} \\
\mu_{y}
\end{pmatrix}, \Sigma=\begin{pmatrix}
\sigma^{2}_{x} & \rho\sigma_{x}\sigma_{y} \\
\rho\sigma_{x}\sigma_{y} & \sigma^{2}_{y}
\end{pmatrix}
$$

Variational AE assumes that all dimensions are independent i.e. $\rho=0$, then:

$$
\Sigma=\begin{pmatrix}
\sigma^{2}_{x} & 0 \\
0 & \sigma^{2}_{y}
\end{pmatrix}
$$

Encoder maps each input to a mean vector and a variance vector in the latent space. 

$$
\vec{\mu}=\begin{pmatrix}
\mu_{x} \\
\mu_{y}
\end{pmatrix},\vec{\sigma}^{2}=\begin{pmatrix}
\sigma^{2}_{x} \\
\sigma^{2}_{y}
\end{pmatrix}
$$

### Encoding data into a point in a latent space

$$
z=\vec{\mu}+\Sigma\epsilon
$$

$z$ is a point in the latent space.
$\epsilon$ is a sample point from the standard normal distribution.
However, need both positive and negative values, so:

$$
\Sigma=e^{ \frac{\log{\vec{\sigma}^{2}}}{2} }
$$

Log can take any value in $(-\infty, \infty)$

### Why Use Multivariate Distribution

- With vanilla AE there are discontinuities in the latent space, therefore some generated images will be poor if empty region sample selected.
- Were sampling a random point around the mean value
- Points in the same area produce very similar images when decoded.
- Reconstruction loss is small
- VAE ensures quasi-continuous latent space.
- Can sample any point in the latent space, expecting the decoder to create well formed outputs.

### AE to VAE: Improving Loss Function

Loss function for vanilla AE: RMS error. Training goal is minimizing difference between original and reconstructed image.

$$
LOSS=RMSE
$$

To move to variational autoencoder, must add *Kullback-Leibler Divergence* to loss function:

$$
LOSS=RMSE+KL
$$

$KL=$ Difference between normal distribution (mean vector, log variance vector) from standard normal distribution.
- Measures the difference between two probability distributions.
- **Note:** it is not a *distance*
	- $KL$ divergence isn't symmetric
	- $KL(A,B)\neq KL(B,A)$
- Can be given in "closed form" with normal distributions

$$ 
D_{KL}(N(\mu,\sigma)|| N(0,1))=\frac{1}{2} \Sigma(1+\log(\sigma^{2})-\mu^{2}-\sigma^{2})
$$ 

$N(\mu,\sigma)$ is the normal distribution with mean and variance vectors
$N(0,1)$ is the standard normal distribution.

$\Sigma:$Sum across all dimensions of the latent space. 

What does the $KL$ loss term do?
- Penalize observations where mean and log variance vectors differ significantly from the parameters of a standard normal distribution (mean vector 0 and log variance 0)
- i.e. pull back a normal distribution towards a standard normal distribution.
- Promotes symmetry around the origin of latent space.
- Decreases chance of large gaps between clusters of points.

### Weighting the Loss Term

$$
LOSS = \alpha \cdot RMSE+KL
$$

$\alpha {\in}\mathbb{R}$ if too large $KL$ becomes insignificant and causes same issue as AE, if too small, poorly reconstructed images due to $KL$ being too significant.

$\alpha$ can be treated as a hyper-parameter to optimize.