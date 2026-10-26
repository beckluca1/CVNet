using System.Numerics;

namespace CVNet;

using VectorD = MathNet.Numerics.LinearAlgebra.Vector<double>;
using MatrixD = MathNet.Numerics.LinearAlgebra.Matrix<double>;
using DenseVectorD = MathNet.Numerics.LinearAlgebra.Double.DenseVector;
using DenseMatrixD = MathNet.Numerics.LinearAlgebra.Double.DenseMatrix;

public static class CVResizeTransformation
{
    // Optimized
    public static VectorD Stretch(
        int currentWidth,
        int currentHeight,
        VectorD pointIn,
        int targetWidth,
        int targetHeight)
    {
        if (pointIn.Count == 2)
            return DenseVectorD.OfArray([pointIn[0] * targetWidth / currentWidth, pointIn[1] * targetHeight / currentHeight]);
        else if (pointIn.Count == 3)
            return DenseVectorD.OfArray([pointIn[0] * targetWidth / currentWidth, pointIn[1] * targetHeight / currentHeight, pointIn[2]]);
        else
            throw new ArgumentException($"Unsupported vector size {pointIn.Count}");
    }

    public static MatrixD Stretch(
        int sourceWidth,
        int sourceHeight,
        MatrixD K,
        int targetWidth,
        int targetHeight)
    {
        double sx = (double)targetWidth / sourceWidth;
        double sy = (double)targetHeight / sourceHeight;

        MatrixD A = MatrixD.Build.DenseOfArray(new double[,]
        {
            { sx, 0.0, 0.0 },
            { 0.0, sy, 0.0 },
            { 0.0, 0.0, 1.0 }
        });

        return A * K;
    }

    // Optimized
    public static VectorD CopyCenter(
        int currentWidth,
        int currentHeight,
        VectorD pointIn,
        int targetWidth,
        int targetHeight)
    {
        double dx = (currentWidth - targetWidth) / 2.0;
        double dy = (currentHeight - targetHeight) / 2.0;

        if (pointIn.Count == 2)
            return DenseVectorD.OfArray([pointIn[0] - dx, pointIn[1] - dy]);
        else if (pointIn.Count == 3)
            return DenseVectorD.OfArray([pointIn[0] - dx, pointIn[1] - dy, pointIn[2]]);
        else
            throw new ArgumentException($"Unsupported vector size {pointIn.Count}");
    }

    public static MatrixD CopyCenter(
        int sourceWidth,
        int sourceHeight,
        MatrixD K,
        int targetWidth,
        int targetHeight)
    {
        // Positive offsets mean cropping from the source.
        // Negative offsets mean padding around the source.
        double offsetX = (sourceWidth - targetWidth) / 2.0;
        double offsetY = (sourceHeight - targetHeight) / 2.0;

        MatrixD A = MatrixD.Build.DenseOfArray(new double[,]
        {
            { 1.0, 0.0, -offsetX },
            { 0.0, 1.0, -offsetY },
            { 0.0, 0.0, 1.0 }
        });

        return A * K;
    }
}