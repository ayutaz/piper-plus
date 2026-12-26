package piperplus

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"strconv"
	"strings"
)

// ZeroShotSpeakerEmbeddingDim is the width of the CAM++ encoder's output
// (CampplusEmbeddingDim), which the public zs-v1 export takes. It is not the
// width of every zero-shot model: a loaded voice resolves its width when it
// is loaded (Voice.SpeakerEmbeddingDim: the graph's static width, else
// config.json's speaker_embedding_dim, else
// "piper-plus: speaker_embedding: dim-unknown"; docs/spec/onnx-io-signature.toml
// [runtime_feed], docs/spec/inference-input-contract.toml
// [speaker_embedding.resolution]).
//
// Deprecated: nothing in this module assumes this width; use
// Voice.SpeakerEmbeddingDim for a loaded model, or CampplusEmbeddingDim for
// the CAM++ encoder's output width.
const ZeroShotSpeakerEmbeddingDim = CampplusEmbeddingDim

// FitSpeakerEmbedding returns a copy of emb with exactly dim values: padded
// with zeros when emb is shorter, truncated when it is longer.
func FitSpeakerEmbedding(emb []float32, dim int) []float32 {
	if dim < 0 {
		dim = 0
	}
	out := make([]float32, dim)
	copy(out, emb)
	return out
}

// LoadSpeakerEmbeddingFile reads a pre-computed speaker embedding from a file.
//
// A file that starts with the NumPy magic (\x93NUMPY) is read as .npy, as
// tests/fixtures/speaker_embedding/cases.json pins for every runtime: format
// 1.0 / 2.0 / 3.0; descr <f4 / >f4 / <f8 / >f8 (float64 is cast to float32);
// the shape's element count in C order (fortran_order only with at most one
// dimension above 1); fewer data bytes than the shape needs is an error,
// bytes after them are ignored. Any other file is raw little-endian float32
// values with no header.
//
// Errors are *SpeakerEmbeddingFileError: a path that does not exist is
// "piper-plus: speaker_embedding: file-not-found"; a file that cannot be
// read or parsed (a directory, no permission, a file with no values, a raw file
// whose size is not a multiple of 4, an .npy of another dtype or truncated)
// is "piper-plus: speaker_embedding: unreadable".
func LoadSpeakerEmbeddingFile(path string) ([]float32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		code := SpeakerEmbeddingFileUnreadable
		if errors.Is(err, fs.ErrNotExist) {
			code = SpeakerEmbeddingFileNotFound
		}
		return nil, &SpeakerEmbeddingFileError{Code: code, Path: path, Err: err}
	}
	emb, err := parseSpeakerEmbeddingFile(data, path)
	if err == nil && len(emb) == 0 {
		err = fmt.Errorf("the file holds no values")
	}
	if err != nil {
		return nil, &SpeakerEmbeddingFileError{Code: SpeakerEmbeddingFileUnreadable, Path: path, Err: err}
	}
	return emb, nil
}

// Codes of a *SpeakerEmbeddingFileError.
const (
	SpeakerEmbeddingFileNotFound   = "file-not-found"
	SpeakerEmbeddingFileUnreadable = "unreadable"
)

// SpeakerEmbeddingFileError reports a speaker embedding file that does not
// exist (SpeakerEmbeddingFileNotFound) or cannot be read or parsed
// (SpeakerEmbeddingFileUnreadable). Its message starts with
// "piper-plus: speaker_embedding: <code>".
type SpeakerEmbeddingFileError struct {
	Code string
	Path string
	Err  error
}

func (e *SpeakerEmbeddingFileError) Error() string {
	return fmt.Sprintf("piper-plus: speaker_embedding: %s (%s: %v)", e.Code, e.Path, e.Err)
}

func (e *SpeakerEmbeddingFileError) Unwrap() error { return e.Err }

// parseSpeakerEmbeddingFile reads the bytes of an .npy or raw float32 file.
func parseSpeakerEmbeddingFile(data []byte, path string) ([]float32, error) {
	if len(data) >= 6 && data[0] == 0x93 && string(data[1:6]) == "NUMPY" {
		return loadNpyFloat32(data, path)
	}

	// Raw binary: every 4 bytes is one little-endian float32.
	if len(data)%4 != 0 {
		return nil, fmt.Errorf("speaker embedding file size (%d bytes) is not a multiple of 4", len(data))
	}
	floats := make([]float32, len(data)/4)
	for i := range floats {
		floats[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
	}
	return floats, nil
}

// loadNpyFloat32 reads an .npy file as float32 values (see
// LoadSpeakerEmbeddingFile for the rules).
func loadNpyFloat32(data []byte, path string) ([]float32, error) {
	if len(data) < 8 {
		return nil, fmt.Errorf("npy file too short: %s", path)
	}
	major, minor := data[6], data[7]

	var headerStart, headerLen int
	switch major {
	case 1:
		if len(data) < 10 {
			return nil, fmt.Errorf("npy v1 file too short: %s", path)
		}
		headerLen = int(binary.LittleEndian.Uint16(data[8:10]))
		headerStart = 10
	case 2, 3:
		if len(data) < 12 {
			return nil, fmt.Errorf("npy v%d file too short: %s", major, path)
		}
		hl := binary.LittleEndian.Uint32(data[8:12])
		if uint64(hl) > uint64(len(data)) {
			return nil, fmt.Errorf("npy header length %d exceeds file size %d: %s", hl, len(data), path)
		}
		headerLen = int(hl)
		headerStart = 12
	default:
		return nil, fmt.Errorf("unsupported npy version %d.%d: %s", major, minor, path)
	}

	dataOffset := headerStart + headerLen
	if dataOffset > len(data) {
		return nil, fmt.Errorf("npy header length %d exceeds file size %d: %s", headerLen, len(data), path)
	}

	hdr, err := parseNpyHeader(string(data[headerStart:dataOffset]))
	if err != nil {
		return nil, fmt.Errorf("npy header: %w: %s", err, path)
	}

	var itemSize int
	var order binary.ByteOrder
	switch hdr.descr {
	case "<f4":
		itemSize, order = 4, binary.LittleEndian
	case ">f4":
		itemSize, order = 4, binary.BigEndian
	case "<f8":
		itemSize, order = 8, binary.LittleEndian
	case ">f8":
		itemSize, order = 8, binary.BigEndian
	default:
		return nil, fmt.Errorf("unsupported npy dtype %q (want <f4, >f4, <f8 or >f8): %s", hdr.descr, path)
	}

	above1, hasZero := 0, false
	for _, d := range hdr.shape {
		if d > 1 {
			above1++
		}
		if d == 0 {
			hasZero = true
		}
	}
	if hdr.fortranOrder && above1 > 1 {
		return nil, fmt.Errorf("npy fortran_order with shape %v is not supported (at most one dimension above 1): %s", hdr.shape, path)
	}

	payload := data[dataOffset:]
	count := 1
	if hasZero {
		count = 0
	} else {
		maxCount := len(payload) / itemSize
		for _, d := range hdr.shape {
			if count > maxCount/d {
				return nil, fmt.Errorf("npy data truncated: shape %v needs more than the %d data bytes: %s", hdr.shape, len(payload), path)
			}
			count *= d
		}
	}
	if count*itemSize > len(payload) {
		return nil, fmt.Errorf("npy data truncated: shape %v needs %d data bytes, file has %d: %s", hdr.shape, count*itemSize, len(payload), path)
	}

	floats := make([]float32, count)
	for i := range floats {
		if itemSize == 4 {
			floats[i] = math.Float32frombits(order.Uint32(payload[i*4:]))
		} else {
			floats[i] = float32(math.Float64frombits(order.Uint64(payload[i*8:])))
		}
	}
	return floats, nil
}

// npyHeader is what loadNpyFloat32 needs from an .npy header dict.
type npyHeader struct {
	descr        string
	fortranOrder bool
	shape        []int
}

// parseNpyHeader reads the Python dict literal of an .npy header, e.g.
// "{'descr': '<f4', 'fortran_order': False, 'shape': (192,), }". All three
// keys are required. A descr that is not a string (a structured dtype) is
// returned as an empty descr so the caller reports it as a dtype error.
func parseNpyHeader(s string) (npyHeader, error) {
	p := &npyHeaderParser{s: strings.TrimRight(s, " \t\r\n\x00")}
	var hdr npyHeader
	var haveDescr, haveFortran, haveShape bool

	p.skipSpace()
	if !p.consume('{') {
		return hdr, fmt.Errorf("not a dict")
	}
	for {
		p.skipSpace()
		if p.consume('}') {
			break
		}
		key, ok := p.str()
		if !ok {
			return hdr, fmt.Errorf("expected a quoted key at offset %d", p.i)
		}
		p.skipSpace()
		if !p.consume(':') {
			return hdr, fmt.Errorf("expected ':' after %q", key)
		}
		p.skipSpace()
		switch key {
		case "descr":
			if v, ok := p.str(); ok {
				hdr.descr = v
			} else if err := p.skipValue(); err != nil {
				return hdr, fmt.Errorf("descr: %w", err)
			}
			haveDescr = true
		case "fortran_order":
			switch {
			case p.word("True"):
				hdr.fortranOrder = true
			case p.word("False"):
				hdr.fortranOrder = false
			default:
				return hdr, fmt.Errorf("fortran_order is not True or False")
			}
			haveFortran = true
		case "shape":
			shape, err := p.intTuple()
			if err != nil {
				return hdr, fmt.Errorf("shape: %w", err)
			}
			hdr.shape = shape
			haveShape = true
		default:
			if err := p.skipValue(); err != nil {
				return hdr, fmt.Errorf("%s: %w", key, err)
			}
		}
		p.skipSpace()
		if p.consume(',') {
			continue
		}
		if p.consume('}') {
			break
		}
		return hdr, fmt.Errorf("expected ',' or '}' at offset %d", p.i)
	}
	p.skipSpace()
	if p.i != len(p.s) {
		return hdr, fmt.Errorf("unexpected text after the dict")
	}
	switch {
	case !haveDescr:
		return hdr, fmt.Errorf("missing 'descr'")
	case !haveFortran:
		return hdr, fmt.Errorf("missing 'fortran_order'")
	case !haveShape:
		return hdr, fmt.Errorf("missing 'shape'")
	}
	return hdr, nil
}

type npyHeaderParser struct {
	s string
	i int
}

func (p *npyHeaderParser) skipSpace() {
	for p.i < len(p.s) && strings.IndexByte(" \t\r\n", p.s[p.i]) >= 0 {
		p.i++
	}
}

func (p *npyHeaderParser) consume(c byte) bool {
	if p.i < len(p.s) && p.s[p.i] == c {
		p.i++
		return true
	}
	return false
}

// word consumes w when it is followed by a non-identifier byte.
func (p *npyHeaderParser) word(w string) bool {
	if !strings.HasPrefix(p.s[p.i:], w) {
		return false
	}
	end := p.i + len(w)
	if end < len(p.s) {
		c := p.s[end]
		if c == '_' || c >= '0' && c <= '9' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' {
			return false
		}
	}
	p.i = end
	return true
}

// str reads a '...' or "..." string (no escapes: the keys and dtype strings
// numpy writes have none).
func (p *npyHeaderParser) str() (string, bool) {
	if p.i >= len(p.s) || (p.s[p.i] != '\'' && p.s[p.i] != '"') {
		return "", false
	}
	q := p.s[p.i]
	end := strings.IndexByte(p.s[p.i+1:], q)
	if end < 0 {
		return "", false
	}
	v := p.s[p.i+1 : p.i+1+end]
	p.i += end + 2
	return v, true
}

// intTuple reads a tuple of non-negative integers: (), (4,), (1, 4).
func (p *npyHeaderParser) intTuple() ([]int, error) {
	if !p.consume('(') {
		return nil, fmt.Errorf("not a tuple")
	}
	out := []int{}
	for {
		p.skipSpace()
		if p.consume(')') {
			return out, nil
		}
		start := p.i
		for p.i < len(p.s) && p.s[p.i] >= '0' && p.s[p.i] <= '9' {
			p.i++
		}
		if p.i == start {
			return nil, fmt.Errorf("not a non-negative integer at offset %d", start)
		}
		n, err := strconv.Atoi(p.s[start:p.i])
		if err != nil {
			return nil, fmt.Errorf("dimension %q: %w", p.s[start:p.i], err)
		}
		out = append(out, n)
		p.skipSpace()
		if p.consume(')') {
			return out, nil
		}
		if !p.consume(',') {
			return nil, fmt.Errorf("expected ',' or ')' at offset %d", p.i)
		}
	}
}

// skipValue skips a value this reader does not use: a string, a word or
// number, or a bracketed list / tuple / dict (as in a structured descr).
func (p *npyHeaderParser) skipValue() error {
	if _, ok := p.str(); ok {
		return nil
	}
	if p.i >= len(p.s) {
		return fmt.Errorf("missing value")
	}
	switch p.s[p.i] {
	case '(', '[', '{':
		depth := 0
		for p.i < len(p.s) {
			switch c := p.s[p.i]; c {
			case '\'', '"':
				if _, ok := p.str(); !ok {
					return fmt.Errorf("unterminated string")
				}
				continue
			case '(', '[', '{':
				depth++
			case ')', ']', '}':
				depth--
			}
			p.i++
			if depth == 0 {
				return nil
			}
		}
		return fmt.Errorf("unterminated value")
	}
	start := p.i
	for p.i < len(p.s) && strings.IndexByte(",}) \t\r\n", p.s[p.i]) < 0 {
		p.i++
	}
	if p.i == start {
		return fmt.Errorf("missing value at offset %d", start)
	}
	return nil
}
