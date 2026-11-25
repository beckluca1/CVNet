using System.Numerics;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.LinearAlgebra.Single;

namespace CVNet;

using VectorD = MathNet.Numerics.LinearAlgebra.Vector<double>;
using MatrixD = MathNet.Numerics.LinearAlgebra.Matrix<double>;
using DenseVectorD = MathNet.Numerics.LinearAlgebra.Double.DenseVector;

public static class CVWarp
{
    private static void warpPerspective<T>(
        CVImage image,
        MatrixD H,
        ref CVImage imageOut)
        where T : unmanaged, INumber<T>
    {
        // Needs the inverse matrix because its calculating the source pixel 
        // while iterating over target pixels
        MatrixD Hinv = H.Inverse();

        Span<T> src = image.BufferAs<T>();
        Span<T> dst = imageOut.BufferAs<T>();

        int srcWidth = image.Width;
        int srcHeight = image.Height;
        int dstWidth = imageOut.Width;
        int dstHeight = imageOut.Height;

        int srcPlane = srcWidth * srcHeight;
        int dstPlane = dstWidth * dstHeight;

        int channels = imageOut.Channels;

        double h00 = Hinv[0, 0], h10 = Hinv[1, 0], h20 = Hinv[2, 0];
        double h01 = Hinv[0, 1], h11 = Hinv[1, 1], h21 = Hinv[2, 1];
        double h02 = Hinv[0, 2], h12 = Hinv[1, 2], h22 = Hinv[2, 2];

        const double eps = 1e-12;

        for (int c = 0; c < channels; c++)
        {
            int srcChannel = c * srcPlane;
            int dstChannel = c * dstPlane;

            for (int y = 0; y < dstHeight; y++)
            {
                int dstRow = dstChannel + y * dstWidth;

                // initial projection for x = 0
                double px = h01 * y + h02;
                double py = h11 * y + h12;
                double pw = h21 * y + h22;

                for (int x = 0; x < dstWidth; x++)
                {
                    if (pw < eps && pw > -eps)
                    {
                        dst[dstRow + x] = T.Zero;
                    }
                    else
                    {
                        double inv = 1.0 / pw;

                        int sx = (int)(px * inv + 0.5);
                        int sy = (int)(py * inv + 0.5);

                        if ((uint)sx < (uint)srcWidth && (uint)sy < (uint)srcHeight)
                            dst[dstRow + x] = src[srcChannel + sy * srcWidth + sx];
                        else
                            dst[dstRow + x] = T.Zero;
                    }

                    // incremental update (critical optimization)
                    px += h00;
                    py += h10;
                    pw += h20;
                }
            }
        }
    }

    public static CVImage WarpPerspective(CVImage image, int targetWidth, int targetHeight, MatrixD H)
    {
        CVImage imageOut = CVImage.Create(targetWidth, targetHeight, image.DataFormat, image.ChannelFormats);

        if (image.DataFormat == CVDataFormat.CV_U8) warpPerspective<byte>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_S8) warpPerspective<sbyte>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_U16) warpPerspective<ushort>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_S16) warpPerspective<short>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_U32) warpPerspective<uint>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_S32) warpPerspective<int>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_U64) warpPerspective<ulong>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_S64) warpPerspective<long>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_F32) warpPerspective<float>(image, H, ref imageOut);
        else if (image.DataFormat == CVDataFormat.CV_F64) warpPerspective<double>(image, H, ref imageOut);

        return imageOut;
    }

    // Keep Image dimensions
    public static CVImage WarpPerspective(CVImage image, MatrixD H)
    {
        return WarpPerspective(image, image.Width, image.Height, H);
    }

    public static CVImage WarpPerspective(CVImage image, MatrixD H, out CVWarpTransform transform)
    {
        transform = new CVWarpTransform(image.Width, image.Height, image.Width, image.Height, H);
        return WarpPerspective(image, image.Width, image.Height, H);
    }

    public static CVImage WarpPerspective(CVImage image, MatrixD H, ref CVTransformList transforms)
    {
        transforms.Transforms.Add(new CVWarpTransform(image.Width, image.Height, image.Width, image.Height, H));
        return WarpPerspective(image, image.Width, image.Height, H);
    }

    // Set new image dimensions
    public static CVImage WarpPerspective(CVImage image, List<VectorD> srcPoints, int targetWidth, int targetHeight, out MatrixD H)
    {
        H = CVHomography.ComputeHomographyQuadExact(srcPoints, targetWidth, targetHeight);
        return WarpPerspective(image, targetWidth, targetHeight, H);
    }

    public static CVImage WarpPerspective(CVImage image, List<VectorD> srcPoints, int targetWidth, int targetHeight, out MatrixD H, out CVWarpTransform transform)
    {
        H = CVHomography.ComputeHomographyQuadExact(srcPoints, targetWidth, targetHeight);
        transform = new CVWarpTransform(image.Width, image.Height, image.Width, image.Height, H);
        return WarpPerspective(image, targetWidth, targetHeight, H);
    }

    public static CVImage WarpPerspective(CVImage image, List<VectorD> srcPoints, int targetWidth, int targetHeight, out MatrixD H, ref CVTransformList transforms)
    {
        H = CVHomography.ComputeHomographyQuadExact(srcPoints, targetWidth, targetHeight);
        transforms.Transforms.Add(new CVWarpTransform(image.Width, image.Height, image.Width, image.Height, H));
        return WarpPerspective(image, targetWidth, targetHeight, H);
    }

    public static double GetQuadAspect(List<VectorD> srcPoints)
    {
        double widthA = (srcPoints[2] - srcPoints[3]).L2Norm();
        double widthB = (srcPoints[1] - srcPoints[0]).L2Norm();

        double heightA = (srcPoints[1] - srcPoints[2]).L2Norm();
        double heightB = (srcPoints[0] - srcPoints[3]).L2Norm();

        double maxWidth = Math.Max(widthA, widthB);
        double maxHeight = Math.Max(heightA, heightB);

        return maxWidth / maxHeight;
    }

    public static void GetQuadBiggerTargetDimensions(int imageWidth, int imageHeight, List<VectorD> srcPoints, out int targetWidth, out int targetHeight)
    {
        double imageAspect = (double)imageWidth / imageHeight;
        double aspect = GetQuadAspect(srcPoints);

        if(aspect > imageAspect)
        {
            targetWidth = (int)(imageHeight * aspect);
            targetHeight = imageHeight;
        }
        else
        {
            targetWidth = imageWidth;
            targetHeight = (int)(imageWidth / aspect);
        }


        targetWidth = Math.Max(targetWidth, imageWidth);
        targetHeight = Math.Max(targetHeight, imageHeight);
    }

    public static void GetQuadSmallerTargetDimensions(int imageWidth, int imageHeight, List<VectorD> srcPoints, out int targetWidth, out int targetHeight)
    {
        double imageAspect = (double)imageWidth / imageHeight;
        double aspect = GetQuadAspect(srcPoints);

        if(aspect < imageAspect)
        {
            targetWidth = (int)(imageHeight * aspect);
            targetHeight = imageHeight;
        }
        else
        {
            targetWidth = imageWidth;
            targetHeight = (int)(imageWidth / aspect);
        }


        targetWidth = Math.Min(targetWidth, imageWidth);
        targetHeight = Math.Min(targetHeight, imageHeight);
    }

    // Compute image dimensions from original image size as min dimension and box aspect ratio
    public static CVImage WarpPerspectiveBiggerDimensions(CVImage image, int width, int height, List<VectorD> srcPoints, out MatrixD H)
    {
        GetQuadSmallerTargetDimensions(width, height, srcPoints, out int targetWidth, out int targetHeight);
        return WarpPerspective(image, srcPoints, targetWidth, targetHeight, out H);
    }

    public static CVImage WarpPerspectiveBiggerDimensions(CVImage image, int width, int height, List<VectorD> srcPoints, out MatrixD H, out CVWarpTransform transform)
    {
        GetQuadSmallerTargetDimensions(width, height, srcPoints, out int targetWidth, out int targetHeight);
        return WarpPerspective(image, srcPoints, targetWidth, targetHeight, out H, out transform);
    }

    public static CVImage WarpPerspectiveBiggerDimensions(CVImage image, int width, int height, List<VectorD> srcPoints, out MatrixD H, ref CVTransformList transforms)
    {
        GetQuadSmallerTargetDimensions(width, height, srcPoints, out int targetWidth, out int targetHeight);
        return WarpPerspective(image, srcPoints, targetWidth, targetHeight, out H, ref transforms);
    }

    // Compute image dimensions from original image size as max dimension and box aspect ratio
    public static CVImage WarpPerspectiveSmallerDimensions(CVImage image, int width, int height, List<VectorD> srcPoints, out MatrixD H)
    {
        GetQuadSmallerTargetDimensions(width, height, srcPoints, out int targetWidth, out int targetHeight);
        return WarpPerspective(image, srcPoints, targetWidth, targetHeight, out H);
    }

    public static CVImage WarpPerspectiveSmallerDimensions(CVImage image, int width, int height, List<VectorD> srcPoints, out MatrixD H, out CVWarpTransform transform)
    {
        GetQuadSmallerTargetDimensions(width, height, srcPoints, out int targetWidth, out int targetHeight);
        return WarpPerspective(image, srcPoints, targetWidth, targetHeight, out H, out transform);
    }

    public static CVImage WarpPerspectiveSmallerDimensions(CVImage image, int width, int height, List<VectorD> srcPoints, out MatrixD H, ref CVTransformList transforms)
    {
        GetQuadSmallerTargetDimensions(width, height, srcPoints, out int targetWidth, out int targetHeight);
        return WarpPerspective(image, srcPoints, targetWidth, targetHeight, out H, ref transforms);
    }

    // Compute image dimensions from original image size as min dimension and box aspect ratio
    public static CVImage WarpPerspectiveBiggerImage(CVImage image, List<VectorD> srcPoints, out MatrixD H)
    {
        return WarpPerspectiveBiggerDimensions(image, image.Width, image.Height, srcPoints, out H);
    }

    public static CVImage WarpPerspectiveBiggerImage(CVImage image, List<VectorD> srcPoints, out MatrixD H, out CVWarpTransform transform)
    {
        return WarpPerspectiveBiggerDimensions(image, image.Width, image.Height, srcPoints, out H, out transform);
    }

    public static CVImage WarpPerspectiveBiggerImage(CVImage image, List<VectorD> srcPoints, out MatrixD H, ref CVTransformList transforms)
    {
        return WarpPerspectiveBiggerDimensions(image, image.Width, image.Height, srcPoints, out H, ref transforms);
    }

    // Compute image dimensions from original image size as max dimension and box aspect ratio
    public static CVImage WarpPerspectiveSmallerImage(CVImage image, List<VectorD> srcPoints, out MatrixD H)
    {
        return WarpPerspectiveSmallerDimensions(image, image.Width, image.Height, srcPoints, out H);
    }

    public static CVImage WarpPerspectiveSmallerImage(CVImage image, List<VectorD> srcPoints, out MatrixD H, out CVWarpTransform transform)
    {
        return WarpPerspectiveSmallerDimensions(image, image.Width, image.Height, srcPoints, out H, out transform);
    }

    public static CVImage WarpPerspectiveSmallerImage(CVImage image, List<VectorD> srcPoints, out MatrixD H, ref CVTransformList transforms)
    {
        return WarpPerspectiveSmallerDimensions(image, image.Width, image.Height, srcPoints, out H, ref transforms);
    }

    public static CVImage MatchImage(CVImage image1, CVImage image2, int hammingDistance)
    {
        CVFeatureDetector.MatchFeaturesOrb(image1, image2, hammingDistance, out List<(int x, int y)> matchedFeatures1, out List<(int x, int y)> matchedFeatures2);

        List<VectorD> matchedFeatures1Vec = new List<VectorD>();
        List<VectorD> matchedFeatures2Vec = new List<VectorD>();

        for (int i = 0; i < matchedFeatures1.Count; i++)
        {
            matchedFeatures1Vec.Add(DenseVectorD.OfArray([matchedFeatures1[i].x, matchedFeatures1[i].y]));
            matchedFeatures2Vec.Add(DenseVectorD.OfArray([matchedFeatures2[i].x, matchedFeatures2[i].y]));
        }

        MatrixD H = CVHomography.ComputeHomographyRansac(matchedFeatures1Vec, matchedFeatures2Vec, 10000, 3.0, out List<int> bestInliers, out double error);
        return WarpPerspective(image2, H);
    }

    public static void RectifyImage(CVImage image1, CVImage image2, MatrixD K1, MatrixD K2, VectorD d1, VectorD d2, int hammingDistance, out CVImage image1Rect, out CVImage image2Rect)
    {
        CVFeatureDetector.MatchFeaturesOrb(image1, image2, hammingDistance, out List<(int x, int y)> matchedFeatures1, out List<(int x, int y)> matchedFeatures2);

        List<VectorD> matchedFeatures1Vec = new List<VectorD>();
        List<VectorD> matchedFeatures2Vec = new List<VectorD>();

        for (int i = 0; i < matchedFeatures1.Count; i++)
        {
            matchedFeatures1Vec.Add(DenseVectorD.OfArray([matchedFeatures1[i].x, matchedFeatures1[i].y]));
            matchedFeatures2Vec.Add(DenseVectorD.OfArray([matchedFeatures2[i].x, matchedFeatures2[i].y]));
        }

        Console.WriteLine($"Features 1: {matchedFeatures1.Count}, 2: {matchedFeatures2.Count}");

        CVCamera.StereoRectifyRansac(matchedFeatures1Vec, matchedFeatures2Vec, K1, K2, d1, d2, 2000, 0.0001, out MatrixD R, out VectorD t, out MatrixD R1, out MatrixD R2, out MatrixD H1, out MatrixD H2);

        Console.WriteLine($"R:");
        Console.WriteLine(R);
        Console.WriteLine($"t:");
        Console.WriteLine(t);

        Console.WriteLine($"H1:");
        Console.WriteLine(H1);
        Console.WriteLine($"H2:");
        Console.WriteLine(H2);

        image1Rect = WarpPerspective(image1, H1);
        image2Rect = WarpPerspective(image2, H2);
    }

    public static MatrixD CreateCanonicalHomography(
        MatrixD K,
        int width,
        int height,
        double canonicalFocalX,
        double canonicalFocalY)
    {
        // Target camera intrinsics
        MatrixD canonicalMatrix = MatrixD.Build.DenseOfArray(
            new double[,]
            {
                { canonicalFocalX, 0.0, (width  - 1) * 0.5 },
                { 0.0, canonicalFocalY, (height - 1) * 0.5 },
                { 0.0, 0.0, 1.0 }
            }
        );

        return canonicalMatrix * K.Inverse();
    }

    public static CVImage WarpToCanonicalImage(CVImage image, MatrixD K, double canonicalFocalX, double canonicalFocalY, out MatrixD H)
    {
        H = CreateCanonicalHomography(K, image.Width, image.Height, canonicalFocalX, canonicalFocalY);
        return WarpPerspective(image, H);
    }

    public static CVImage WarpToCanonicalImage(CVImage image, MatrixD K, double canonicalFocalX, double canonicalFocalY, out MatrixD H, out CVWarpTransform transform)
    {
        H = CreateCanonicalHomography(K, image.Width, image.Height, canonicalFocalX, canonicalFocalY);
        transform = new CVWarpTransform(image.Width, image.Height, image.Width, image.Height, H);
        return WarpPerspective(image, H);
    }

    public static CVImage WarpToCanonicalImage(CVImage image, MatrixD K, double canonicalFocalX, double canonicalFocalY, out MatrixD H, ref CVTransformList transforms)
    {
        H = CreateCanonicalHomography(K, image.Width, image.Height, canonicalFocalX, canonicalFocalY);
        transforms.Transforms.Add(new CVWarpTransform(image.Width, image.Height, image.Width, image.Height, H));
        return WarpPerspective(image, H);
    }
}