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
