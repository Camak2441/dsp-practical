### A Pluto.jl notebook ###
# v0.20.20

using Markdown
using InteractiveUtils

# ╔═╡ 2999eab0-be41-11f0-a01c-657f5798e1cf
using DSP, WAV, FFTW, Plots, Plots.PlotMeasures, HDF5

# ╔═╡ 08d7a9b3-fe13-4da7-b66d-3c1dbe72089b
md"""
# a)
"""

# ╔═╡ 17daee6f-2e02-45a4-9051-bb7a643d065c
function load_iq(fn)
	len = div(filesize(fn), sizeof(ComplexF32))
	z = Vector{ComplexF32}(undef,len)
	read!(fn, z)
end

# ╔═╡ 49072b0b-24f0-4384-b818-827832a3adad
fm96 = load_iq("iq-fm-96M-240k.dat")

# ╔═╡ 0e6b770f-ac22-4741-ad7b-b46ddf14edd3
fm96_fs = 240e3

# ╔═╡ 7ce7f3ce-37ee-45f3-9bca-748a2ab4b796
function diff(iq, fs)
	len = size(iq)[1]
	(iq[3:len] .- iq[1:len - 2]) .* fs ./ 2
end

# ╔═╡ ff55f087-63f6-414c-8ed8-b13d854cb722
md"""
The function `diff` estimates the derivative of the given IQ signal.
"""

# ╔═╡ 1af34a38-91e0-4425-8d0b-1fd4ca5d0190
fm_demodulate(iq, fs) =
	diff(iq, fs) ./ iq[2:size(iq)[1] - 1] ./ im

# ╔═╡ 1f5997a5-3c6e-47df-b98f-cd8150ce5b59
md"""
The function `fm_demodulate` divides the derivative by the frequency-modulated signal itself to retrieve the signal.

The division by $j$ is necessary to ensure that the phase of the signal is correct for when the real part is taken. Real rescaling can be dropped, since all of the later operations are linear, and the signal will be rescaled to use the full range of the outputted wav file. 
"""

# ╔═╡ 6d2ee0c4-cc20-4c65-8d32-4540f6fdaec5
rescale_to_01(x) =
	(x .- minimum(x)) ./ (maximum(x) .- minimum(x))

# ╔═╡ 80c8509e-29cd-4908-a69e-41a6676834c9
low_pass_filt(fc, x; fs=240e3) = 
	filtfilt(digitalfilter(
				Lowpass(fc), 
				FIRWindow(Windows.hamming(101)); 
				fs=fs
			), x)

# ╔═╡ 39f60de4-c1e2-4c7f-bbfd-3fdd73834188
fm96_demod = fm_demodulate(fm96, fm96_fs)

# ╔═╡ 4bc5b949-83c9-465a-b8d7-07e1e3c66349
fm96_lowpass = low_pass_filt(16e3, fm96_demod; fs=fm96_fs)

# ╔═╡ da30b68d-17f4-47d7-ac3f-90500eba3fd6
ds_fs = 48e3

# ╔═╡ 783531a9-0cd2-4e10-b5ce-217397c6771d
fm96_ds = real.(fm96_lowpass[1:Int(fm96_fs / ds_fs):size(fm96_lowpass)[1]])

# ╔═╡ 88d87651-8f90-45e0-9fdf-2c0b936368ea
fm96_rs = Int16.(round.(rescale_to_01(fm96_ds) .* 65535 .- 32768))

# ╔═╡ 4d59cd76-15ca-4e94-98f0-42cfc40600d0
wavwrite(fm96_rs, "iq-fm-96M-48k.wav", Fs=ds_fs, nbits=16)

# ╔═╡ 9e9f78a5-1ea0-4934-adb2-9fc5f1e1064d
wavplay("iq-fm-96M-48k.wav")

# ╔═╡ f4549728-aa48-4067-982d-02d500711ef8
md"""
The resulting audio has some noise, but the words being said can be clearly heard. 
"""

# ╔═╡ 9bad6539-994a-435e-ac10-4df9045d6c04
md"""
# b)

Note that $f_c=97.0\text{MHz}$ and $f_{\text{BBC}}=96.0\text{MHz}$. 

So instead of the IQ sampling perfectly cancelling out the modulation frequency, it produces the following signal:

$$e^{2\pi j\left(f_\text{BBC}-f_c+\int_0^t s(\tau)d\tau\right)}$$
$$=e^{2\pi j\left(f_\text{BBC}-f_c\right)}\cdot e^{2\pi j\int_0^t s(\tau)d\tau}$$

Therefore multiplying by a phasor of frequency $f_c-f_\text{BBC}$ centres the signal.
"""

# ╔═╡ 5b80c7fc-ed06-4d28-8f48-232c6ba9bc41
fm97 = load_iq("iq-fm-97M-3.6M.dat")

# ╔═╡ f81e4e5c-efa1-463c-b6c1-0da4d0198afb
fm97_fs = 3.6e6

# ╔═╡ 6ab23437-8c30-418d-b2a6-363fa6a434a0
fm97_fc = 97.0e6

# ╔═╡ d643894a-7be3-4870-854e-aba7aaa7c0b1
fbbc = 96.0e6

# ╔═╡ cc9b4684-1731-4b89-b68f-daf2fda497cb
shift_f(x, df, fs) =
	x .* exp.(2 * pi * im * df .* (1:size(x)[1]) ./ fs)

# ╔═╡ fc52e8b6-ef1e-4e24-b0bb-6928bd10d51d
fm97_shifted = shift_f(fm97, fm97_fc - fbbc, fm97_fs)

# ╔═╡ 6196bc98-da88-4f4b-aa4d-f3bfc582b380
fm97_lowpass = low_pass_filt(200e3, fm97_shifted, fs=fm97_fs)

# ╔═╡ d642c9f0-850e-4080-92fd-df5b9b5f73ca
spectrogram(window_size, signal, fs; window_f=Windows.hamming, min_f=500, max_f=1700) =
	begin
		block_gap = window_size ÷ 2
		window = window_f(window_size)
		block_number = (size(signal)[1] - window_size)÷block_gap
		
		result = complex(zeros(window_size, block_number))
		for i = 1:block_number
			result[:, i] .= fftshift(fft(signal[i*block_gap:i*block_gap + window_size - 1] .* window))
		end
		t_samples = size(result)[2]
		half_fs = fs / 2
		min_f_sample = ceil(Int, window_size * (min_f + half_fs) / fs)
		max_f_sample = floor(Int, window_size * (max_f + half_fs) / fs)
		(0:t_samples - 1) .* block_gap ./ fs, (min_f_sample:max_f_sample) .* fs ./ window_size .- half_fs, result[min_f_sample:max_f_sample, :]
	end

# ╔═╡ cdd45570-acc9-407a-a8b6-95e84f3765de
t_range, f_range, t_spectrogram = spectrogram(1024, fm97_lowpass[1:10000], 3600000; min_f=-500000, max_f=500000)

# ╔═╡ 4f666129-f55a-4500-9024-e551b7a965f6
heatmap(
	t_range, 
	(f_range .+ 96.0e6) / 1e6, 
	log.(abs.(t_spectrogram)),
	minorticks=10, tick_direction = :out,
	xlabel="Time [s]", ylabel="Frequency [MHz]",
	title="Spectrogram of the Shifted Signal")

# ╔═╡ 1d4e097d-bfd1-484e-b4b8-44bf24687312
md"""
The frequency space displayed ranges from $f_c-f_s/2$ to $f_c+f_s/2$. Therefore the "zero" frequency after the DFT is the centre frequency for the IQ signal. There is a clear peak at $96.0\text{MHz}$, which is the radio signal. The power in frequencies beyond $200\text{kHz}$ from the centre is low, which is a result of the low-pass filter. The first side bands $20\text{kHz}$ from the central band are visible. 
"""

# ╔═╡ 42ca7112-02cb-44a1-96bc-d31baac05960
t_range_zoomed, f_range_zoomed, t_spectrogram_zoomed = spectrogram(8192, fm97_lowpass[1:Int(0.9e6)], 3600000; min_f=-60000, max_f=60000)

# ╔═╡ 9a6ca846-f407-49e8-a96c-a548fbb4a843
heatmap(
	t_range_zoomed, 
	(f_range_zoomed .+ 96.0e6) / 1e6, 
	log.(abs.(t_spectrogram_zoomed)),
	minorticks=10, tick_direction = :out,
	xlabel="Time [s]", ylabel="Frequency [MHz]",
	title="Spectrogram of the Shifted Signal")

# ╔═╡ af039d4c-0036-437b-8405-90589750ef4c
md"""
The significantly zoomed in spectrogram clearly displays the signal transmitted in the variation of the peak frequency around $96.0\text{MHz}$. It also shows that the modulation frequency is $20\text{kHz}$. Further side bands (all spaced $20\text{kHz}$ apart) are also clearly visible in this spectrogram.
"""

# ╔═╡ 62be68f8-a08d-449c-bb46-9e2aa8cc5ea3
t_range_full, f_range_full, t_spectrogram_full = spectrogram(256, fm97[1:10000], fm97_fs; min_f=-1.7e6, max_f=1.7e6)

# ╔═╡ 7dcff75d-14bf-4017-8213-5f85089d5cce
heatmap(
	t_range_full, 
	(f_range_full .+ fm97_fc) / 1e6, 
	abs.(t_spectrogram_full),
	yticks=95:1:100, minorticks=10, tick_direction = :out,
	xlabel="Time [s]", ylabel="Frequency [MHz]",
	title="Spectrogram of the Recorded Signal")

# ╔═╡ 18096d07-7ed3-4388-a960-221dc3b21277
md"""
The spectograph shows signals at the frequencies $96.0\text{MHz}$, $97.2\text{MHz}$, and $98.5\text{MHz}$. 
"""

# ╔═╡ 877a91a2-759f-4822-9f9f-25d9d5e62aa7
function fm_demod_downsample(iq, fs, fsratio, fcs, fcm)
	x_shifted = shift_f(iq, fcs - fcm, fs)
	x_lowpass = low_pass_filt(200e3, x_shifted, fs=fs)
	x_demod = fm_demodulate(x_lowpass, fs)
	x_demod_lowpass = low_pass_filt(16e3, x_demod, fs=fs)
	x_ds = real.(x_demod_lowpass[1:fsratio:size(x_demod_lowpass)[1]])
	Int16.(round.(rescale_to_01(x_ds) .* 65535 .- 32768))
end

# ╔═╡ 22034d02-9b41-4ef7-9770-7d4792a088cd
fm96_0 = fm_demod_downsample(fm97, fm97_fs, Int(fm97_fs / ds_fs), fm97_fc, 96.0e6)

# ╔═╡ 711a9ca5-3ce5-4b4e-bbbc-d060fd024765
fm97_2 = fm_demod_downsample(fm97, fm97_fs, Int(fm97_fs / ds_fs), fm97_fc, 97.2e6)

# ╔═╡ 94b3d956-5533-4caf-9d4b-e62c917e4de2
fm98_5 = fm_demod_downsample(fm97, fm97_fs, Int(fm97_fs / ds_fs), fm97_fc, 98.5e6)

# ╔═╡ cd62c174-f8b3-4ced-94db-afb47a3b22e1
wavwrite(cat(fm96_0, fm97_2, fm98_5, dims=1), "iq-fm-97M-combined.wav", Fs=ds_fs, nbits=16)

# ╔═╡ 01040ad4-6f43-481a-ac22-f1f244fd281c
wavplay("iq-fm-97M-combined.wav")

# ╔═╡ ce541e97-1f58-43ab-9095-93f89f2a7731
md"""
Signals from all three frequencies have been clearly extracted.
"""

# ╔═╡ c14fa454-f19d-43c1-9d65-38c502b2aaba
md"""
# c)
"""

# ╔═╡ f93c7075-92ba-400d-9318-cbb7671b44d6
md"""
Speed of light in $\text{m/s}$.
"""

# ╔═╡ 69f6c73b-e264-45a2-9135-54f71b27ec42
c = 299792458

# ╔═╡ 7ac9154a-455b-495e-8357-e1b68acf5bd0
radar1 = h5read("radar1.hdf5", "iq")

# ╔═╡ deb8a6a9-6ba3-4fd3-886f-1ea10d720ec0
nt1 = h5read("radar1.hdf5", "nt")

# ╔═╡ f9ca0505-8bf2-4bc6-9b8a-e2865d5cdf71
nr1 = h5read("radar1.hdf5", "nr")

# ╔═╡ 536dc485-ee1b-4504-a735-3ce6b622e8b8
np1 = h5read("radar1.hdf5", "np")

# ╔═╡ cbaeead5-a7ff-4aed-b4ee-736d5ac6c5d6
radar2 = h5read("radar2.hdf5", "iq")

# ╔═╡ 994b698d-d788-40dc-bcd6-2a74535e689e
nt2 = h5read("radar2.hdf5", "nt")

# ╔═╡ a7f03877-ab10-4520-8e40-7e88eb24c37b
nr2 = h5read("radar2.hdf5", "nr")

# ╔═╡ 927884fc-6781-46bb-aa1b-3dd464f79215
np2 = h5read("radar2.hdf5", "np")

# ╔═╡ 75516f73-6743-4f8c-bf33-30be663bb76c
function plot_xcorr(pulse, nt, nr, fs)
	plot((nt:nr - 1) * c / fs / 2 / 1000,
		 abs.(xcorr(pulse[nt + 1:nt + nr], pulse[1:nt]))[nt:nr - 1], 
		 linecolor=:blue, label="", 
		 size=(800, 250), bottom_margin=15pt,
		 yticks=[0],
		 minorticks=5, tick_direction=:out,
		 xlabel="Distance [km]")
end

# ╔═╡ e9b06b72-3751-4262-871b-fa23eaa2d54f
md"""
I discount the first and last nt - 1 samples from the cross-correlation. This ensures only values generated by a full overlap of the transmitted signal over the received signal are used. 

The distance calculation is as follows:

$$t=\frac{2d}{c}$$

$$t=\frac{n}{f_s}$$

Therefore,

$$d=\frac{nc}{2f_s}$$

The code has an additional division by 1000 to convert from metres to kilometres. 
"""

# ╔═╡ 18020b38-c0fb-4af6-a93b-975e3623b90e
md"""
This signal has very little noise, so the peaks are clearly visible. 

There are peaks at $1.0\text{km}$, $2.0\text{km}$, $2.8\text{km}$, $3.0\text{km}$, $4.0\text{km}$, $5.0\text{km}$.
"""

# ╔═╡ 2a8e6709-96f1-4f5f-8006-17b63273fe61
md"""
Three of the peaks are clear, but it is not obvious if there are more peaks, or if some have been hidden in the noise. The three clear peaks are at $1.0\text{km}$, $2.0\text{km}$, and $4.0\text{km}$. There could be additional peaks at $1.4\text{km}$, $1.9\text{km}$, $2.1\text{km}$, $2.6\text{km}$, and $3.2\text{km}$. 
"""

# ╔═╡ 8f1a3717-d900-4fea-85d0-866f7e21363c
function non_coherent_ave(radar, nt, nr, np)
	x = zeros(nt + nr)
	for i = 0:np - 1
		bi = i * (nt + nr)
		x[:] .+= abs.(radar[bi + 1:bi + nt + nr])
	end
	x ./ np
end

# ╔═╡ dea2ecb7-90db-4190-9663-bd014b1f0e94
function coherent_ave(radar, nt, nr, np)
	x = complex(zeros(nt + nr))
	for i = 0:np - 1
		bi = i * (nt + nr)
		x[:] .+= radar[bi + 1:bi + nt + nr]
	end
	x ./ np
end

# ╔═╡ cceb3a74-91cf-49a0-8382-7116f65ad487
md"""
Non-coherent averaging has made all the peaks clearly visible. There was a peak at $1.4\text{km}$ which was obscured by the noise. Note that the base cross correlation is no longer at zero: since there is no longer phase information, the signal now has a base amplitude from the noise. 

The peaks are wider because without the phase information, the emitted signal becomes very close to a rectangle, resulting in the distinctive triangular peaks. The fact that the signal is close to a rectangle is a consequence of the encoding used: BPSK modulation has $0$ and $1$ as $-1$ and $+1$ in IQ space. Therefore, the amplitude of the emitted $0$ and $1$ are the same, so the only dips are due to the transitions between the bits not being perfect. 
"""

# ╔═╡ d6c980db-2fab-4db7-9e15-57af8bf91981
plot(non_coherent_ave(radar2, nt2, nr2, np2)[1:nt2], 
	 linecolor=:blue, label="", 
	 size=(800, 250), bottom_margin=15pt,
	 yticks=[0],
	 tick_direction=:out,
	 xlabel="Sample",
	 title="The Emitted Signal after Non-coherent Averaging")

# ╔═╡ 8880e4ac-24b3-4ba3-b27b-cf1f3b08ddd4
md"""
Coherent averaging has made the peaks harder to see.
"""

# ╔═╡ b660ce34-ef58-407a-9879-2b75f43c49ad
function extract_ts(radar, nt, nr, np)
	x = complex(zeros(nt * np))
	for i = 0:np - 1
		bi = i * (nt + nr)
		x[i * nt + 1: i * nt + nt] .= radar[bi + 1:bi + nt]
	end
	x
end

# ╔═╡ 91cc6ec8-ba76-4677-8fe9-08ef2fddbea3
plot((1:nt2 * 10) / nt2,
	 [real.(extract_ts(radar2, nt2, nr2, 10)), 
	  imag.(extract_ts(radar2, nt2, nr2, 10))], 
	 linecolor=[:blue :red], label=["real" "imag"], 
	 size=(800, 250), bottom_margin=15pt,
	 xticks=1:256, yticks=[0],
	 tick_direction=:out,
	 xlabel="Emission",
	 title="The Emitted Signal")

# ╔═╡ 855ebc7b-5e8a-4278-916a-2e9eedcecdfb
plot([real.(coherent_ave(radar2, nt2, nr2, np2)[1:nt2]), 
	  imag.(coherent_ave(radar2, nt2, nr2, np2)[1:nt2])], 
	 linecolor=[:blue :red], label=["real" "imag"], 
	 size=(800, 250), bottom_margin=15pt,
	 yticks=[0],
	 tick_direction=:out,
	 xlabel="Sample",
	 title="The Emitted Signal after Coherent Averaging")

# ╔═╡ 9c37929b-c7c8-419e-a7d9-fdb597ba344a
md"""
The plots above shows why: the emitted, and therefore the reflected signal, do not have a constant phase. Therefore, when coherently averaged, the emitted signal cancels itself, resulting in a much weaker signal than with non-coherent averaging. 
"""

# ╔═╡ d31099f6-9fec-422d-b7ae-908e044d0168
function xcm(radar, nt, nr, np)
	xc = complex(zeros(nr + nt - 1, np))
	for i = 0:255
		bi = (nt + nr)*i
		xc[:, i + 1] .= xcorr(radar[bi + nt + 1:bi + nt + nr], radar[bi + 1:bi + nt])
	end
	xc
end

# ╔═╡ 57ab409b-4ca5-4dd4-97d6-043e03dadcd8
function extract_doppler(xc)
	xf = copy(xc)
	ns, np = size(xf)
	for i = 1:ns
		xf[i, np:-1:1] .= fftshift(fft(xc[i, :]))
	end
	xf
end

# ╔═╡ 91fd8a72-6f07-49ad-9c45-1f6fbf09c32d
function radar_plot(radar, nt, nr, np, fc, fs; 
					minv = -400, maxv = 400, vstep = 200,
					mind = 0.5, maxd = 6, dstep = 1,
				   	minorticks = 5)
	xc = xcm(radar, nt, nr, np)[nt:nr - 1,:]
	xf = extract_doppler(xc)
	f = (-(np/2) + 1:1:(np/2)) / np * fs / (nt + nr)
	v = c * f / 2 / fc
	d = (nt:nr - 1) / fs / 2 * c / 1000
	minv = max(v[1], minv)
	maxv = min(v[end], maxv)
	mind = max(d[1], mind)
	maxd = min(d[end], maxd)
	minvi = floor(Int, (minv - v[1]) / (v[end] - v[1]) * np) + 1
	maxvi = ceil(Int, (maxv - v[1]) / (v[end] - v[1]) * np) + 1
	mindi = floor(Int, (mind - d[1]) / (d[end] - d[1]) * (nr - nt - 1)) + 1
	maxdi = ceil(Int, (maxd - d[1]) / (d[end] - d[1]) * (nr - nt - 1)) + 1
	xticks = (ceil(minv / vstep):floor(maxv / vstep)) * vstep
	yticks = (ceil(mind / dstep):floor(maxd / dstep)) * dstep
	heatmap(
		v[minvi:maxvi],
		d[mindi:maxdi],
		abs.(xf[mindi:maxdi, minvi:maxvi]),
		xticks=xticks,
		yticks=yticks,
		minorticks=minorticks, tick_direction=:out,
		xlabel="Velocity [m/s]", ylabel="Distance [km]",
		c=:blues)
	vline!(xticks, c=:teal, alpha=0.1, label="")
	hline!(yticks, c=:teal, alpha=0.1, label="")
	vline!((ceil(minv/vstep*minorticks):floor(maxv/vstep*minorticks)) 
		* vstep / minorticks, 
		   c=:teal, alpha=0.05, label="")
	hline!((ceil(mind/dstep*minorticks):floor(maxd/dstep*minorticks)) 
		* dstep / minorticks,
		   c=:teal, alpha=0.05, label="")
end

# ╔═╡ f45c4445-d368-4f7b-8c2c-634c26b95a20
md"""
I used the following reasoning to convert the frequency of the phase shift to the velocity:

The time period of the phase shift is the time it takes for the object to move half a wavelength away. Note that when the object is approaching the radar, the phase is decreasing, so the frequency of the phase shift is negative. 

Therefore,

$$\frac{1}{f}=\frac{\lambda}{2v}$$

$$v=\frac{\lambda f}{2}$$

$$v=\frac{cf}{2f_c}$$
"""

# ╔═╡ 45b1bc75-00d3-43cc-8a68-f0f90c83c8b1
c_fc = 2.45e9

# ╔═╡ bd6c1c99-c1c1-45d4-b50e-bb658d0f4718
c_fs = 50.0e6

# ╔═╡ 10b269c4-f541-4dae-b053-c23617f1be8c
begin
	plot_xcorr(radar1, nt1, nr1, c_fs)
	title!("First Pulse xcorr for radar1.hdf5")
end

# ╔═╡ 096a09a5-a478-4443-836c-73db3a288f0e
begin
	plot_xcorr(radar2, nt2, nr2, c_fs)
	title!("First Pulse xcorr for radar2.hdf5")
end

# ╔═╡ 8859e1ed-2eae-400b-a30a-42e02db7c254
begin
	plot_xcorr(non_coherent_ave(radar2, nt2, nr2, np2), nt2, nr2, c_fs)
	title!("Non-coherent Averaged xcorr for radar2.hdf5")
end

# ╔═╡ 64723142-1804-4e2e-a756-4cce7334cddb
begin
	plot_xcorr(abs.(coherent_ave(radar2, nt2, nr2, np2)), nt2, nr2, c_fs)
	title!("Coherent Averaged xcorr for radar2.hdf5")
end

# ╔═╡ e03db777-0e6c-4fa6-991f-d7d9a4418945
begin
	radar_plot(radar1, nt1, nr1, np1, c_fc, c_fs)
	title!("Radar Plot for radar1.hdf5")
end

# ╔═╡ 08813ef7-ed27-4f10-9cd6-d4a14bf700b2
md"""
The objects from the radar scan are:

 $1.0\text{km}$ away, stationary \
$2.0\text{km}$ away, stationary \
$2.8\text{km}$ away, receding at $40\text{m/s}$ \
$3.0\text{km}$ away, approaching at $280\text{m/s}$ \
$4.0\text{km}$ away, receding at $200\text{m/s}$ \
$5.0\text{km}$ away, stationary

This matches the given sample radar plot. 
"""

# ╔═╡ 63f788e3-e6af-486d-8be8-f7a293b97ee2
begin
	radar_plot(radar2, nt2, nr2, np2, c_fc, c_fs, maxd=5.2)
	title!("Radar Plot for radar2.hdf5")
end

# ╔═╡ 150321f9-3a90-4af2-8748-5ecb16bda5bf
md"""
The objects from the radar scan are:

 $1.0\text{km}$ away, approaching at $200\text{m/s}$ \
$1.4\text{km}$ away, receding at $240\text{m/s}$ \
$2.0\text{km}$ away, stationary \
$4.0\text{km}$ away, stationary

The object 1km is the greatest potential cause for concern. At its calculated speed, it would arrive at the radar station in 5 seconds. 

Compared to `radar1.hdf5`, the background noise is more visible, but not by enough to visibly obscure the peaks. 
"""

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
DSP = "717857b8-e6f2-59f4-9121-6e50c889abd2"
FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
HDF5 = "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
WAV = "8149f6b0-98f6-5db9-b78f-408fbbb8ef88"

[compat]
DSP = "~0.8.4"
FFTW = "~1.10.0"
HDF5 = "~0.17.2"
Plots = "~1.41.1"
WAV = "~1.2.0"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.12.1"
manifest_format = "2.0"
project_hash = "b1bdd25642f1dea95087563b0d1b66bbbafb2300"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

    [deps.AbstractFFTs.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.Bessels]]
git-tree-sha1 = "4435559dc39793d53a9e3d278e185e920b4619ef"
uuid = "0e736298-9ec6-45e8-9647-e4fc86a2fe38"
version = "0.2.8"

[[deps.BitFlags]]
git-tree-sha1 = "0691e34b3bb8be9307330f88d1a3c3f25466c24d"
uuid = "d1d4a3ce-64b1-5f1a-9ba4-7e7e69966f35"
version = "0.1.9"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "LZO_jll", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "fde3bf89aead2e723284a8ff9cdf5b551ed700e8"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.5+0"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "962834c22b66e32aa10f7611c08c8ca4e20749a9"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.8"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "b0fd3f56fa442f81e0a47815c92245acfaaa4e34"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.31.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "67e11ee83a43eb71ddc950302c53bf33f0690dfe"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.1"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "8b3b6f87ce8f65a2b4f857528fd8d70086cd72b1"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "37ea44092930b1811e666c3bc38065d7d87fcc74"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.1"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.3.0+1"

[[deps.ConcurrentUtilities]]
deps = ["Serialization", "Sockets"]
git-tree-sha1 = "d9d26935a0bcffc87d2613ce14c527c99fc543fd"
uuid = "f0e56b4a-5159-44fe-b623-3e5288b988bb"
version = "2.5.0"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

    [deps.ConstructionBase.weakdeps]
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.DSP]]
deps = ["Bessels", "FFTW", "IterTools", "LinearAlgebra", "Polynomials", "Random", "Reexport", "SpecialFunctions", "Statistics"]
git-tree-sha1 = "5989debfc3b38f736e69724818210c67ffee4352"
uuid = "717857b8-e6f2-59f4-9121-6e50c889abd2"
version = "0.8.4"

    [deps.DSP.extensions]
    OffsetArraysExt = "OffsetArrays"

    [deps.DSP.weakdeps]
    OffsetArrays = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "6c72198e6a101cccdd4c9731d3985e904ba26037"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.1"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.Dbus_jll]]
deps = ["Artifacts", "Expat_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "473e9afc9cf30814eb67ffa5f2db7df82c3ad9fd"
uuid = "ee1fde0b-3d02-5ea6-8484-8dfef6360eab"
version = "1.16.2+0"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.6.0"

[[deps.EpollShim_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a4be429317c42cfae6a7fc03c31bad1970c310d"
uuid = "2702e6a9-849d-5ed8-8c21-79e8b8f9ee43"
version = "0.0.20230411+1"

[[deps.ExceptionUnwrapping]]
deps = ["Test"]
git-tree-sha1 = "d36f682e590a83d63d1c7dbd287573764682d12a"
uuid = "460bff9d-24e4-43bc-9d9f-a8973cb893f4"
version = "0.1.11"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "27af30de8b5445644e8ffe3bcb0d72049c089cf1"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.7.3+0"

[[deps.FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "95ecf07c2eea562b5adbd0696af6db62c0f52560"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.5"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "ccc81ba5e42497f4e76553a5545665eed577a663"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "8.0.0+0"

[[deps.FFTW]]
deps = ["AbstractFFTs", "FFTW_jll", "Libdl", "LinearAlgebra", "MKL_jll", "Preferences", "Reexport"]
git-tree-sha1 = "97f08406df914023af55ade2f843c39e99c5d969"
uuid = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
version = "1.10.0"

[[deps.FFTW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6d6219a004b8cf1e0b4dbe27a2860b8e04eba0be"
uuid = "f5851436-0d7a-5f13-b9de-f02708fd171a"
version = "3.3.11+0"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "d60eb76f37d7e5a40cc2e7c36974d864b82dc802"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.17.1"
weakdeps = ["HTTP"]

    [deps.FileIO.extensions]
    HTTPExt = "HTTP"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FixedPointNumbers]]
deps = ["Statistics"]
git-tree-sha1 = "05882d6995ae5c12bb5f36dd2ed3f61c98cbb172"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.5"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "f85dac9a96a01087df6e3a749840015a0ca3817d"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.17.1+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "2c5512e11c791d1baed2049c5652441b28fc6a31"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.13.4+0"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.GLFW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libglvnd_jll", "Xorg_libXcursor_jll", "Xorg_libXi_jll", "Xorg_libXinerama_jll", "Xorg_libXrandr_jll", "libdecor_jll", "xkbcommon_jll"]
git-tree-sha1 = "fcb0584ff34e25155876418979d4c8971243bb89"
uuid = "0656b61e-2033-5cc2-a64a-77c0f6c09b89"
version = "3.4.0+2"

[[deps.GR]]
deps = ["Artifacts", "Base64", "DelimitedFiles", "Downloads", "GR_jll", "HTTP", "JSON", "Libdl", "LinearAlgebra", "Preferences", "Printf", "Qt6Wayland_jll", "Random", "Serialization", "Sockets", "TOML", "Tar", "Test", "p7zip_jll"]
git-tree-sha1 = "1828eb7275491981fa5f1752a5e126e8f26f8741"
uuid = "28b8d3ca-fb5f-59d9-8090-bfdbd6d07a71"
version = "0.73.17"

[[deps.GR_jll]]
deps = ["Artifacts", "Bzip2_jll", "Cairo_jll", "FFMPEG_jll", "Fontconfig_jll", "FreeType2_jll", "GLFW_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pixman_jll", "Qt6Base_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "27299071cc29e409488ada41ec7643e0ab19091f"
uuid = "d2c73de3-f751-5644-a686-071e5b155ba9"
version = "0.73.17+0"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Ghostscript_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Zlib_jll"]
git-tree-sha1 = "38044a04637976140074d0b0621c1edf0eb531fd"
uuid = "61579ee1-b43e-5ca0-a5da-69d92c66a64b"
version = "9.55.1+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "50c11ffab2a3d50192a228c313f05b5b5dc5acb2"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.86.0+0"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a6dbda1fd736d60cc477d99f2e7a042acfa46e8"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.15+0"

[[deps.Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[deps.HDF5]]
deps = ["Compat", "HDF5_jll", "Libdl", "MPIPreferences", "Mmap", "Preferences", "Printf", "Random", "Requires", "UUIDs"]
git-tree-sha1 = "e856eef26cf5bf2b0f95f8f4fc37553c72c8641c"
uuid = "f67ccb44-e63f-5c2f-98bd-6dc0ccc4ba2f"
version = "0.17.2"

    [deps.HDF5.extensions]
    MPIExt = "MPI"

    [deps.HDF5.weakdeps]
    MPI = "da04e1cc-30fd-572f-bb4f-1f8673147195"

[[deps.HDF5_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LazyArtifacts", "LibCURL_jll", "Libdl", "MPICH_jll", "MPIPreferences", "MPItrampoline_jll", "MicrosoftMPI_jll", "OpenMPI_jll", "OpenSSL_jll", "TOML", "Zlib_jll", "libaec_jll"]
git-tree-sha1 = "e94f84da9af7ce9c6be049e9067e511e17ff89ec"
uuid = "0234f1f7-429e-5d53-9886-15a909be8d59"
version = "1.14.6+0"

[[deps.HTTP]]
deps = ["Base64", "CodecZlib", "ConcurrentUtilities", "Dates", "ExceptionUnwrapping", "Logging", "LoggingExtras", "MbedTLS", "NetworkOptions", "OpenSSL", "PrecompileTools", "Random", "SimpleBufferStream", "Sockets", "URIs", "UUIDs"]
git-tree-sha1 = "5e6fe50ae7f23d171f44e311c2960294aaa0beb5"
uuid = "cd3eb016-35fb-5094-929b-558a96fad6f3"
version = "1.10.19"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "f923f9a774fcf3f5cb761bfa43aeadd689714813"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "8.5.1+0"

[[deps.Hwloc_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "XML2_jll", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "3d468106a05408f9f7b6f161d9e7715159af247b"
uuid = "e33a78d0-f292-5ffc-b300-72abe9b543c8"
version = "2.12.2+0"

[[deps.IntelOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl"]
git-tree-sha1 = "ec1debd61c300961f98064cfb21287613ad7f303"
uuid = "1d5cc7b8-4909-519e-a0f8-d0f5ad9712d0"
version = "2025.2.0+0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.IterTools]]
git-tree-sha1 = "42d5f897009e7ff2cf88db414a389e5ed1bdd023"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.10.0"

[[deps.JLFzf]]
deps = ["REPL", "Random", "fzf_jll"]
git-tree-sha1 = "82f7acdc599b65e0f8ccd270ffa1467c21cb647b"
uuid = "1019f520-868f-41f5-a6de-eb00f4b6a39c"
version = "0.1.11"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "0533e564aae234aff59ab625543145446d8b6ec2"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.1"

[[deps.JSON]]
deps = ["Dates", "Logging", "Parsers", "PrecompileTools", "StructUtils", "UUIDs", "Unicode"]
git-tree-sha1 = "06ea418d0c95878c8f3031023951edcf25b9e0ef"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "1.2.0"

    [deps.JSON.extensions]
    JSONArrowExt = ["ArrowTypes"]

    [deps.JSON.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "4255f0032eafd6451d707a51d5f0248b8a165e4d"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.1.3+0"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aaafe88dccbd957a8d82f7d05be9b69172e0cee3"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.0.1+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eb62a3deb62fc6d8822c0c4bef73e4412419c5d8"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "18.1.8+0"

[[deps.LZO_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1c602b1127f4751facb671441ca72715cc95938a"
uuid = "dd4b983a-f0e5-5f8d-a1b7-129d4a5fb1ac"
version = "2.10.3+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "dda21b8cbd6a6c40d9d02a73230f9d70fed6918c"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.0"

[[deps.Latexify]]
deps = ["Format", "Ghostscript_jll", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "44f93c47f9cd6c7e431f2f2091fcba8f01cd7e8f"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.10"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"
    TectonicExt = "tectonic_jll"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"
    tectonic_jll = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"

[[deps.LazyArtifacts]]
deps = ["Artifacts", "Pkg"]
uuid = "4af54fe1-eca0-43a8-85a7-787d91b784e3"
version = "1.11.0"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.11.1+1"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "OpenSSL_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "OpenSSL_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.3+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "3acf07f130a76f87c041cfb2ff7d7284ca67b072"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.41.2+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "f04133fe05eff1667d2054c53d59f9122383fe05"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.2+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "2a7a12fc0a4e7fb773450d17975322aa77142106"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.41.2+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.12.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.LoggingExtras]]
deps = ["Dates", "Logging"]
git-tree-sha1 = "f00544d95982ea270145636c181ceda21c4e2575"
uuid = "e6f89c97-d47a-5376-807f-9c37f3926c36"
version = "1.2.0"

[[deps.MKL_jll]]
deps = ["Artifacts", "IntelOpenMP_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "oneTBB_jll"]
git-tree-sha1 = "282cadc186e7b2ae0eeadbd7a4dffed4196ae2aa"
uuid = "856f044c-d86e-5d09-b602-aeab76dc8ba7"
version = "2025.2.0+0"

[[deps.MPICH_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Hwloc_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML"]
git-tree-sha1 = "9341048b9f723f2ae2a72a5269ac2f15f80534dc"
uuid = "7cb0a576-ebde-5e09-9194-50597f1243b4"
version = "4.3.2+0"

[[deps.MPIPreferences]]
deps = ["Libdl", "Preferences"]
git-tree-sha1 = "c105fe467859e7f6e9a852cb15cb4301126fac07"
uuid = "3da0fdf6-3ccc-4f1b-acd9-58baa6c99267"
version = "0.1.11"

[[deps.MPItrampoline_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML"]
git-tree-sha1 = "e214f2a20bdd64c04cd3e4ff62d3c9be7e969a59"
uuid = "f1f71cc9-e9ae-5b93-9b94-4fe0e1ad3748"
version = "5.5.4+0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MbedTLS]]
deps = ["Dates", "MbedTLS_jll", "MozillaCACerts_jll", "NetworkOptions", "Random", "Sockets"]
git-tree-sha1 = "c067a280ddc25f196b5e7df3877c6b226d390aaf"
uuid = "739be429-bea8-5141-9913-cc70e7f3736d"
version = "1.1.9"

[[deps.MbedTLS_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "3cce3511ca2c6f87b19c34ffc623417ed2798cbd"
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"
version = "2.28.10+0"

[[deps.Measures]]
git-tree-sha1 = "c13304c81eec1ed3af7fc20e75fb6b26092a1102"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.2"

[[deps.MicrosoftMPI_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "bc95bf4149bf535c09602e3acdf950d9b4376227"
uuid = "9237b28f-5490-5468-be7b-bb81f5f5e6cf"
version = "10.1.4+3"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2025.5.20"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "9b8215b1ee9e78a293f99797cd31375471b2bcae"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.3"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.29+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenMPI_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Hwloc_jll", "JLLWrappers", "LazyArtifacts", "Libdl", "MPIPreferences", "TOML", "Zlib_jll"]
git-tree-sha1 = "ec764453819f802fc1e144bfe750c454181bd66d"
uuid = "fe0851c0-eecd-5654-98d4-656369965a5c"
version = "5.0.8+0"

[[deps.OpenSSL]]
deps = ["BitFlags", "Dates", "MozillaCACerts_jll", "OpenSSL_jll", "Sockets"]
git-tree-sha1 = "f1a7e086c677df53e064e0fdd2c9d0b0833e3f6e"
uuid = "4d8831e6-92b7-49fb-bdf8-b643e874388c"
version = "1.5.0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.1+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c392fc5dd032381919e3b22dd32d6443760ce7ea"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.5.2+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.44.0+1"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1f7f9bbd5f7a2e5a9f7d96e51c9754454ea7f60b"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.56.4+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "7d2f8f21da5db6a806faf7b9b292296da42b2810"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.3"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "db76b1ecd5e9715f3d043cec13b2ec93ce015d53"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.44.2+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.12.0"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PlotThemes]]
deps = ["PlotUtils", "Statistics"]
git-tree-sha1 = "41031ef3a1be6f5bbbf3e8073f210556daeae5ca"
uuid = "ccf2f8ad-2431-5c83-bf29-c5338b663b6a"
version = "3.3.0"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Random", "Reexport", "StableRNGs", "Statistics"]
git-tree-sha1 = "3ca9a356cd2e113c420f2c13bea19f8d3fb1cb18"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.4.3"

[[deps.Plots]]
deps = ["Base64", "Contour", "Dates", "Downloads", "FFMPEG", "FixedPointNumbers", "GR", "JLFzf", "JSON", "LaTeXStrings", "Latexify", "LinearAlgebra", "Measures", "NaNMath", "Pkg", "PlotThemes", "PlotUtils", "PrecompileTools", "Printf", "REPL", "Random", "RecipesBase", "RecipesPipeline", "Reexport", "RelocatableFolders", "Requires", "Scratch", "Showoff", "SparseArrays", "Statistics", "StatsBase", "TOML", "UUIDs", "UnicodeFun", "Unzip"]
git-tree-sha1 = "12ce661880f8e309569074a61d3767e5756a199f"
uuid = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
version = "1.41.1"

    [deps.Plots.extensions]
    FileIOExt = "FileIO"
    GeometryBasicsExt = "GeometryBasics"
    IJuliaExt = "IJulia"
    ImageInTerminalExt = "ImageInTerminal"
    UnitfulExt = "Unitful"

    [deps.Plots.weakdeps]
    FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
    GeometryBasics = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"
    ImageInTerminal = "d8c32880-2388-543b-8c61-d9f865259254"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Polynomials]]
deps = ["LinearAlgebra", "OrderedCollections", "RecipesBase", "Requires", "Setfield", "SparseArrays"]
git-tree-sha1 = "972089912ba299fba87671b025cd0da74f5f54f7"
uuid = "f27b6e38-b328-58d1-80ce-0feddd5e7a45"
version = "4.1.0"

    [deps.Polynomials.extensions]
    PolynomialsChainRulesCoreExt = "ChainRulesCore"
    PolynomialsFFTWExt = "FFTW"
    PolynomialsMakieExt = "Makie"
    PolynomialsMutableArithmeticsExt = "MutableArithmetics"

    [deps.Polynomials.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    FFTW = "7a1cc6ca-52ef-59f5-83cd-3a7055c09341"
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    MutableArithmetics = "d8a4904e-b15c-11e9-3269-09a3773c0cb0"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "07a921781cab75691315adc645096ed5e370cb77"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.3"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "0f27480397253da18fe2c12a4ba4eb9eb208bf3d"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.0"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

[[deps.Qt6Base_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Fontconfig_jll", "Glib_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "OpenSSL_jll", "Vulkan_Loader_jll", "Xorg_libSM_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Xorg_libxcb_jll", "Xorg_xcb_util_cursor_jll", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_keysyms_jll", "Xorg_xcb_util_renderutil_jll", "Xorg_xcb_util_wm_jll", "Zlib_jll", "libinput_jll", "xkbcommon_jll"]
git-tree-sha1 = "34f7e5d2861083ec7596af8b8c092531facf2192"
uuid = "c0090381-4147-56d7-9ebc-da0b1113ec56"
version = "6.8.2+2"

[[deps.Qt6Declarative_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6ShaderTools_jll"]
git-tree-sha1 = "da7adf145cce0d44e892626e647f9dcbe9cb3e10"
uuid = "629bc702-f1f5-5709-abd5-49b8460ea067"
version = "6.8.2+1"

[[deps.Qt6ShaderTools_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "9eca9fc3fe515d619ce004c83c31ffd3f85c7ccf"
uuid = "ce943373-25bb-56aa-8eca-768745ed7b5a"
version = "6.8.2+1"

[[deps.Qt6Wayland_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6Declarative_jll"]
git-tree-sha1 = "8f528b0851b5b7025032818eb5abbeb8a736f853"
uuid = "e99dba38-086e-5de3-a5b1-6e4c66e897c3"
version = "6.8.2+2"

[[deps.REPL]]
deps = ["InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RecipesBase]]
deps = ["PrecompileTools"]
git-tree-sha1 = "5c3d09cc4f31f5fc6af001c250bf1278733100ff"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.3.4"

[[deps.RecipesPipeline]]
deps = ["Dates", "NaNMath", "PlotUtils", "PrecompileTools", "RecipesBase"]
git-tree-sha1 = "45cf9fd0ca5839d06ef333c8201714e888486342"
uuid = "01d81517-befc-4cb6-b9ec-a95719d0359c"
version = "0.6.12"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Setfield]]
deps = ["ConstructionBase", "Future", "MacroTools", "StaticArraysCore"]
git-tree-sha1 = "c5391c6ace3bc430ca630251d02ea9687169ca68"
uuid = "efcf1570-3423-57d1-acb7-fd33fddbac46"
version = "1.1.2"

[[deps.Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[deps.SimpleBufferStream]]
git-tree-sha1 = "f305871d2f381d21527c770d4788c06c097c9bc1"
uuid = "777ac1f9-54b0-4bf8-805c-2214025038e7"
version = "1.2.0"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "64d974c2e6fdf07f8155b5b2ca2ffa9069b608d9"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.2"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.12.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "f2685b435df2613e25fc10ad8c26dddb8640f547"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.6.1"

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

    [deps.SpecialFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"

[[deps.StableRNGs]]
deps = ["Random"]
git-tree-sha1 = "95af145932c2ed859b63329952ce8d633719f091"
uuid = "860ef19b-820b-49d6-a774-d7a799459cd3"
version = "1.0.3"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "ae3bb1eb3bba077cd276bc5cfc337cc65c3075c0"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.1"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "9d72a13a3f4dd3795a195ac5a44d7d6ff5f552ff"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.7.1"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "a136f98cefaf3e2924a66bd75173d1c891ab7453"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.7"

[[deps.StructUtils]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "cd47aa083c9c7bdeb7b92de26deb46d6a33163c9"
uuid = "ec057cc2-7a8d-4b58-b3b3-92acb9f63b42"
version = "2.5.1"

    [deps.StructUtils.extensions]
    StructUtilsMeasurementsExt = ["Measurements"]
    StructUtilsTablesExt = ["Tables"]

    [deps.StructUtils.weakdeps]
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.8.3+2"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.URIs]]
git-tree-sha1 = "bef26fb046d031353ef97a82e3fdb6afe7f21b1a"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.6.1"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unzip]]
git-tree-sha1 = "ca0969166a028236229f63514992fc073799bb78"
uuid = "41fe7b60-77ed-43a1-b4f0-825fd5a5650d"
version = "0.2.0"

[[deps.Vulkan_Loader_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Wayland_jll", "Xorg_libX11_jll", "Xorg_libXrandr_jll", "xkbcommon_jll"]
git-tree-sha1 = "2f0486047a07670caad3a81a075d2e518acc5c59"
uuid = "a44049a8-05dd-5a78-86c9-5fde0876e88c"
version = "1.3.243+0"

[[deps.WAV]]
deps = ["Base64", "FileIO", "Libdl", "Logging"]
git-tree-sha1 = "7e7e1b4686995aaf4ecaaf52f6cd824fa6bd6aa5"
uuid = "8149f6b0-98f6-5db9-b78f-408fbbb8ef88"
version = "1.2.0"

[[deps.Wayland_jll]]
deps = ["Artifacts", "EpollShim_jll", "Expat_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "96478df35bbc2f3e1e791bc7a3d0eeee559e60e9"
uuid = "a2964d1f-97da-50d4-b82a-358c7fce9d89"
version = "1.24.0+0"

[[deps.XML2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libiconv_jll", "Zlib_jll"]
git-tree-sha1 = "80d3930c6347cfce7ccf96bd3bafdf079d9c0390"
uuid = "02c8fc9c-b97f-50b9-bbe4-9be30ff0a78a"
version = "2.13.9+0"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "fee71455b0aaa3440dfdd54a9a36ccef829be7d4"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.1+0"

[[deps.Xorg_libICE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3ea76ee3f4facd7a64684f9af25310825ee3668"
uuid = "f67eecfb-183a-506d-b269-f58e52b52d7c"
version = "1.1.2+0"

[[deps.Xorg_libSM_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libICE_jll"]
git-tree-sha1 = "9c7ad99c629a44f81e7799eb05ec2746abb5d588"
uuid = "c834827a-8449-5923-a945-d239c165b7dd"
version = "1.2.6+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "b5899b25d17bf1889d25906fb9deed5da0c15b3b"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.12+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXcursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXfixes_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c74ca84bbabc18c4547014765d194ff0b4dc9da"
uuid = "935fb764-8cf2-53bf-bb30-45bb1f8bf724"
version = "1.2.4+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a4c0ee07ad36bf8bbce1c3bb52d21fb1e0b987fb"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.7+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "75e00946e43621e09d431d9b95818ee751e6b2ef"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.2+0"

[[deps.Xorg_libXi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXfixes_jll"]
git-tree-sha1 = "a376af5c7ae60d29825164db40787f15c80c7c54"
uuid = "a51aa0fd-4e3c-5386-b890-e753decda492"
version = "1.8.3+0"

[[deps.Xorg_libXinerama_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll"]
git-tree-sha1 = "a5bc75478d323358a90dc36766f3c99ba7feb024"
uuid = "d1454406-59df-5ea1-beac-c340f2130bc3"
version = "1.1.6+0"

[[deps.Xorg_libXrandr_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "aff463c82a773cb86061bce8d53a0d976854923e"
uuid = "ec84b674-ba8e-5d96-8ba1-2a689ba10484"
version = "1.5.5+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "7ed9347888fac59a618302ee38216dd0379c480d"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.12+0"

[[deps.Xorg_libpciaccess_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "4909eb8f1cbf6bd4b1c30dd18b2ead9019ef2fad"
uuid = "a65dc6b1-eb27-53a1-bb3e-dea574b5389e"
version = "0.18.1+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_libxkbfile_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "e3150c7400c41e207012b41659591f083f3ef795"
uuid = "cc61e674-0454-545c-8b26-ed2c68acab7a"
version = "1.1.3+0"

[[deps.Xorg_xcb_util_cursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_jll", "Xorg_xcb_util_renderutil_jll"]
git-tree-sha1 = "9750dc53819eba4e9a20be42349a6d3b86c7cdf8"
uuid = "e920d4aa-a673-5f3a-b3d7-f755a4d47c43"
version = "0.1.6+0"

[[deps.Xorg_xcb_util_image_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f4fc02e384b74418679983a97385644b67e1263b"
uuid = "12413925-8142-5f55-bb0e-6d7ca50bb09b"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll"]
git-tree-sha1 = "68da27247e7d8d8dafd1fcf0c3654ad6506f5f97"
uuid = "2def613f-5ad1-5310-b15b-b15d46f528f5"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_keysyms_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "44ec54b0e2acd408b0fb361e1e9244c60c9c3dd4"
uuid = "975044d2-76e6-5fbe-bf08-97ce7c6574c7"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_renderutil_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "5b0263b6d080716a02544c55fdff2c8d7f9a16a0"
uuid = "0d47668e-0667-5a69-a72c-f761630bfb7e"
version = "0.3.10+0"

[[deps.Xorg_xcb_util_wm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f233c83cad1fa0e70b7771e0e21b061a116f2763"
uuid = "c22f9ab0-d5fe-5066-847c-f4bb1cd4e361"
version = "0.4.2+0"

[[deps.Xorg_xkbcomp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxkbfile_jll"]
git-tree-sha1 = "801a858fc9fb90c11ffddee1801bb06a738bda9b"
uuid = "35661453-b289-5fab-8a00-3d9160c6a3a4"
version = "1.4.7+0"

[[deps.Xorg_xkeyboard_config_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xkbcomp_jll"]
git-tree-sha1 = "00af7ebdc563c9217ecc67776d1bbf037dbcebf4"
uuid = "33bec58e-1273-512f-9401-5d533626f822"
version = "2.44.0+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.1+2"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.eudev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c3b0e6196d50eab0c5ed34021aaa0bb463489510"
uuid = "35ca27e7-8b34-5b7f-bca9-bdc33f59eb06"
version = "3.2.14+0"

[[deps.fzf_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6a34e0e0960190ac2a4363a1bd003504772d631"
uuid = "214eeab7-80f7-51ab-84ad-2988db7cef09"
version = "0.61.1+0"

[[deps.libaec_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1aa23f01927b2dac46db77a56b31088feee0a491"
uuid = "477f73a3-ac25-53e9-8cc3-50b2fa2566f0"
version = "1.1.4+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "371cc681c00a3ccc3fbc5c0fb91f58ba9bec1ecf"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.13.1+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "125eedcb0a4a0bba65b657251ce1d27c8714e9d6"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.4+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libdecor_jll]]
deps = ["Artifacts", "Dbus_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "Pango_jll", "Wayland_jll", "xkbcommon_jll"]
git-tree-sha1 = "9bf7903af251d2050b467f76bdbe57ce541f7f4f"
uuid = "1183f4f0-6f2a-5f1a-908b-139f9cdfea6f"
version = "0.2.2+0"

[[deps.libevdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "56d643b57b188d30cccc25e331d416d3d358e557"
uuid = "2db6ffa8-e38f-5e21-84af-90c45d0032cc"
version = "1.13.4+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libinput_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "eudev_jll", "libevdev_jll", "mtdev_jll"]
git-tree-sha1 = "91d05d7f4a9f67205bd6cf395e488009fe85b499"
uuid = "36db933b-70db-51c0-b978-0f229ee0e533"
version = "1.28.1+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "07b6a107d926093898e82b3b1db657ebe33134ec"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.50+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.mtdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b4d631fd51f2e9cdd93724ae25b2efc198b059b1"
uuid = "009596ad-96f7-51b1-9f1b-5ce2d5e8a71e"
version = "1.1.7+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.64.0+1"

[[deps.oneTBB_jll]]
deps = ["Artifacts", "JLLWrappers", "LazyArtifacts", "Libdl"]
git-tree-sha1 = "1350188a69a6e46f799d3945beef36435ed7262f"
uuid = "1317d2d5-d96f-522e-a858-c73665f53c3e"
version = "2022.0.0+1"

[[deps.p7zip_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.5.0+2"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e7b67590c14d487e734dcb925924c5dc43ec85f3"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.1.0+0"

[[deps.xkbcommon_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xkeyboard_config_jll"]
git-tree-sha1 = "fbf139bce07a534df0e699dbb5f5cc9346f95cc1"
uuid = "d8fb68d0-12a3-5cfd-a85a-d49703b185fd"
version = "1.9.2+0"
"""

# ╔═╡ Cell order:
# ╟─2999eab0-be41-11f0-a01c-657f5798e1cf
# ╟─08d7a9b3-fe13-4da7-b66d-3c1dbe72089b
# ╠═17daee6f-2e02-45a4-9051-bb7a643d065c
# ╠═49072b0b-24f0-4384-b818-827832a3adad
# ╠═0e6b770f-ac22-4741-ad7b-b46ddf14edd3
# ╠═7ce7f3ce-37ee-45f3-9bca-748a2ab4b796
# ╟─ff55f087-63f6-414c-8ed8-b13d854cb722
# ╠═1af34a38-91e0-4425-8d0b-1fd4ca5d0190
# ╟─1f5997a5-3c6e-47df-b98f-cd8150ce5b59
# ╠═6d2ee0c4-cc20-4c65-8d32-4540f6fdaec5
# ╠═80c8509e-29cd-4908-a69e-41a6676834c9
# ╠═39f60de4-c1e2-4c7f-bbfd-3fdd73834188
# ╠═4bc5b949-83c9-465a-b8d7-07e1e3c66349
# ╠═da30b68d-17f4-47d7-ac3f-90500eba3fd6
# ╠═783531a9-0cd2-4e10-b5ce-217397c6771d
# ╠═88d87651-8f90-45e0-9fdf-2c0b936368ea
# ╠═4d59cd76-15ca-4e94-98f0-42cfc40600d0
# ╠═9e9f78a5-1ea0-4934-adb2-9fc5f1e1064d
# ╟─f4549728-aa48-4067-982d-02d500711ef8
# ╟─9bad6539-994a-435e-ac10-4df9045d6c04
# ╠═5b80c7fc-ed06-4d28-8f48-232c6ba9bc41
# ╠═f81e4e5c-efa1-463c-b6c1-0da4d0198afb
# ╠═6ab23437-8c30-418d-b2a6-363fa6a434a0
# ╠═d643894a-7be3-4870-854e-aba7aaa7c0b1
# ╠═cc9b4684-1731-4b89-b68f-daf2fda497cb
# ╠═fc52e8b6-ef1e-4e24-b0bb-6928bd10d51d
# ╠═6196bc98-da88-4f4b-aa4d-f3bfc582b380
# ╠═d642c9f0-850e-4080-92fd-df5b9b5f73ca
# ╠═cdd45570-acc9-407a-a8b6-95e84f3765de
# ╠═4f666129-f55a-4500-9024-e551b7a965f6
# ╟─1d4e097d-bfd1-484e-b4b8-44bf24687312
# ╠═42ca7112-02cb-44a1-96bc-d31baac05960
# ╠═9a6ca846-f407-49e8-a96c-a548fbb4a843
# ╟─af039d4c-0036-437b-8405-90589750ef4c
# ╠═62be68f8-a08d-449c-bb46-9e2aa8cc5ea3
# ╠═7dcff75d-14bf-4017-8213-5f85089d5cce
# ╟─18096d07-7ed3-4388-a960-221dc3b21277
# ╠═877a91a2-759f-4822-9f9f-25d9d5e62aa7
# ╠═22034d02-9b41-4ef7-9770-7d4792a088cd
# ╠═711a9ca5-3ce5-4b4e-bbbc-d060fd024765
# ╠═94b3d956-5533-4caf-9d4b-e62c917e4de2
# ╠═cd62c174-f8b3-4ced-94db-afb47a3b22e1
# ╠═01040ad4-6f43-481a-ac22-f1f244fd281c
# ╟─ce541e97-1f58-43ab-9095-93f89f2a7731
# ╟─c14fa454-f19d-43c1-9d65-38c502b2aaba
# ╟─f93c7075-92ba-400d-9318-cbb7671b44d6
# ╠═69f6c73b-e264-45a2-9135-54f71b27ec42
# ╠═7ac9154a-455b-495e-8357-e1b68acf5bd0
# ╠═deb8a6a9-6ba3-4fd3-886f-1ea10d720ec0
# ╠═f9ca0505-8bf2-4bc6-9b8a-e2865d5cdf71
# ╠═536dc485-ee1b-4504-a735-3ce6b622e8b8
# ╠═cbaeead5-a7ff-4aed-b4ee-736d5ac6c5d6
# ╠═994b698d-d788-40dc-bcd6-2a74535e689e
# ╠═a7f03877-ab10-4520-8e40-7e88eb24c37b
# ╠═927884fc-6781-46bb-aa1b-3dd464f79215
# ╠═75516f73-6743-4f8c-bf33-30be663bb76c
# ╟─e9b06b72-3751-4262-871b-fa23eaa2d54f
# ╠═10b269c4-f541-4dae-b053-c23617f1be8c
# ╟─18020b38-c0fb-4af6-a93b-975e3623b90e
# ╠═096a09a5-a478-4443-836c-73db3a288f0e
# ╟─2a8e6709-96f1-4f5f-8006-17b63273fe61
# ╠═8f1a3717-d900-4fea-85d0-866f7e21363c
# ╠═dea2ecb7-90db-4190-9663-bd014b1f0e94
# ╠═8859e1ed-2eae-400b-a30a-42e02db7c254
# ╟─cceb3a74-91cf-49a0-8382-7116f65ad487
# ╠═d6c980db-2fab-4db7-9e15-57af8bf91981
# ╠═64723142-1804-4e2e-a756-4cce7334cddb
# ╟─8880e4ac-24b3-4ba3-b27b-cf1f3b08ddd4
# ╠═b660ce34-ef58-407a-9879-2b75f43c49ad
# ╠═91cc6ec8-ba76-4677-8fe9-08ef2fddbea3
# ╠═855ebc7b-5e8a-4278-916a-2e9eedcecdfb
# ╟─9c37929b-c7c8-419e-a7d9-fdb597ba344a
# ╠═d31099f6-9fec-422d-b7ae-908e044d0168
# ╠═57ab409b-4ca5-4dd4-97d6-043e03dadcd8
# ╠═91fd8a72-6f07-49ad-9c45-1f6fbf09c32d
# ╟─f45c4445-d368-4f7b-8c2c-634c26b95a20
# ╠═45b1bc75-00d3-43cc-8a68-f0f90c83c8b1
# ╠═bd6c1c99-c1c1-45d4-b50e-bb658d0f4718
# ╠═e03db777-0e6c-4fa6-991f-d7d9a4418945
# ╟─08813ef7-ed27-4f10-9cd6-d4a14bf700b2
# ╠═63f788e3-e6af-486d-8be8-f7a293b97ee2
# ╟─150321f9-3a90-4af2-8748-5ecb16bda5bf
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
