using System.Text;

namespace PiperPlus.Core.Tests;

/// <summary>
/// Builds a one-node ONNX model (<c>Identity</c>, float32, shape
/// <c>[1, width]</c>) by writing the protobuf by hand, so a test can load a
/// graph whose input is as wide as it needs: a static width, or a dynamic
/// (symbolic) axis when <c>width</c> is <c>null</c>. Only the input metadata
/// matters to the tests that use it.
/// </summary>
internal static class TinyOnnx
{
    private const int FloatElemType = 1;

    /// <summary>An <c>Identity</c> graph from <paramref name="inputName"/> to <c>out</c>.</summary>
    /// <param name="inputName">The input's name.</param>
    /// <param name="width">The second axis, or <c>null</c> for a symbolic axis.</param>
    /// <returns>The serialized <c>ModelProto</c>.</returns>
    internal static byte[] Identity(string inputName, int? width)
    {
        byte[] node = Concat(Str(1, inputName), Str(2, "out"), Str(4, "Identity"));
        byte[] graph = Concat(
            Msg(1, node),
            Str(2, "tiny"),
            Msg(11, ValueInfo(inputName, width)),
            Msg(12, ValueInfo("out", width)));
        byte[] opset = Concat(Str(1, string.Empty), Varint(2, 13));
        return Concat(Varint(1, 7), Msg(8, opset), Msg(7, graph));
    }

    private static byte[] ValueInfo(string name, int? width)
    {
        byte[] batch = Msg(1, Varint(1, 1));
        byte[] second = width is int w ? Msg(1, Varint(1, w)) : Msg(1, Str(2, "dim"));
        byte[] shape = Concat(batch, second);
        byte[] tensor = Concat(Varint(1, FloatElemType), Msg(2, shape));
        byte[] type = Msg(1, tensor);
        return Concat(Str(1, name), Msg(2, type));
    }

    private static byte[] Varint(int field, long value) => Concat(Key(field, 0), Raw((ulong)value));

    private static byte[] Str(int field, string value) => Msg(field, Encoding.UTF8.GetBytes(value));

    private static byte[] Msg(int field, byte[] body) => Concat(Key(field, 2), Raw((ulong)body.Length), body);

    private static byte[] Key(int field, int wireType) => Raw((ulong)((field << 3) | wireType));

    private static byte[] Raw(ulong value)
    {
        var bytes = new List<byte>();
        do
        {
            byte b = (byte)(value & 0x7F);
            value >>= 7;
            bytes.Add(value == 0 ? b : (byte)(b | 0x80));
        }
        while (value != 0);
        return [.. bytes];
    }

    private static byte[] Concat(params byte[][] parts) => [.. parts.SelectMany(p => p)];
}
