# Data and software credits

The instrument recordings come from Google's NSynth dataset by Jesse Engel,
Cinjon Resnick, Adam Roberts, Sander Dieleman, Douglas Eck, Mohammad Norouzi,
and Karen Simonyan. The preprocessing code crops recordings to sustain windows
and keeps the original note identifiers. [NSynth](https://magenta.tensorflow.org/datasets/nsynth) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Harmonic synthesis, impulse-response construction, and FFT convolution in
`harmonic_graffiti/dsp.py` adapt code from ACIDS-IRCAM's PyTorch DDSP
implementation. [Source at the reused commit](https://github.com/acids-ircam/ddsp_pytorch/blob/9db246f48dba66e9b2133691d7abf4af6ede0279/ddsp/core.py) · [Apache-2.0 license](third_party/ddsp_pytorch/LICENSE)
