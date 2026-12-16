# Third-party notices

nlohmann/json v3.11.3 is vendored in third_party/nlohmann for UTF-8 JSON parsing.
The [MIT license](third_party/nlohmann/LICENSE.MIT) must accompany distributions.
The single header from https://cdn.jsdelivr.net/gh/nlohmann/json@v3.11.3/single_include/nlohmann/json.hpp
has SHA-256 9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6.

## OpenOCRv2

The model files under models/OpenOCRv2 are unchanged from the
[Yesianrohn/OpenOCRv2 snapshot](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/8737eab03a270d2707c0b8ae7ad62b21b55650c7).
The upstream model card declares Apache-2.0. See models/OpenOCRv2/README.md
and third_party/Apache-2.0.txt in the source tree, or licenses/OpenOCRv2-README.md
and licenses/Apache-2.0.txt in the bundled app. The three lock files provide
file digests. Reference Python implementations are fetched separately for development.

lw.OpenOCR is an independent implementation. No endorsement by the OpenOCR project is implied.

## Test input

The line fixture and Studio screenshot use the
[PP-OCR sample](https://github.com/lxw112190/lw.PPOCR.C/blob/v1.0.0/models/ppocrv6-tiny/sample.jpg).
The line crop and source digest are recorded in reference/pytorch/golden.json.

## Windows dependencies

The app requires .NET Framework 4.8. The package includes dependency licenses
and notices in licenses/ alongside the license for nlohmann/json.
