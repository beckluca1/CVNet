
namespace CVNet;

public static class CVOpticalFlow
{
    private static void CalculateGradients(
        Span<float> image,
        int width,
        int height,
        Span<float> gradientX,
        Span<float> gradientY)
    {
        for (int y = 1; y < height - 1; y++)
        {
            int row = y * width;

            for (int x = 1; x < width - 1; x++)
            {
                int index = row + x;

                gradientX[index] =
                    (image[index + 1] -
                    image[index - 1]) * 0.5f;

                gradientY[index] =
                    (image[index + width] -
                    image[index - width]) * 0.5f;
            }
        }
    }

    private static float[] CreateWindowWeights(
        int windowSize,
        float sigma)
    {
        float[] weights = new float[
            windowSize * windowSize];

        int radius = windowSize / 2;

        float sum = 0;

        for (int y = -radius; y <= radius; y++)
        {
            for (int x = -radius; x <= radius; x++)
            {
                float weight = (float)Math.Exp(
                    -(x * x + y * y) /
                    (2.0f * sigma * sigma));

                int index =
                    (x + radius) +
                    (y + radius) * windowSize;

                weights[index] = weight;
                sum += weight;
            }
        }

        // Normalize weights
        for (int i = 0; i < weights.Length; i++)
            weights[i] /= sum;

        return weights;
    }


    // ------------------------------------------------------------
    // 4. Bilinear interpolation
    // ------------------------------------------------------------

    private static float SampleBilinear(
        Span<float> image,
        int width,
        int height,
        float x,
        float y)
    {
        if (x < 0 || y < 0 ||
            x >= width - 1 || y >= height - 1)
            return 0;

        int x0 = (int)x;
        int y0 = (int)y;

        float fx = x - x0;
        float fy = y - y0;

        int index = x0 + y0 * width;

        float p00 = image[index];
        float p10 = image[index + 1];
        float p01 = image[index + width];
        float p11 = image[index + width + 1];

        float top = p00 + fx * (p10 - p00);
        float bottom = p01 + fx * (p11 - p01);

        return top + fy * (bottom - top);
    }


    // ------------------------------------------------------------
    // 5. Iterative Lucas-Kanade optical flow
    // ------------------------------------------------------------

    public static CVImage CalculateFlow(
        CVImage image1,
        CVImage image2,
        int windowSize = 5,
        int iterations = 5,
        float gaussianSigma = 1.0f,
        float windowSigma = 1.5f,
        float minEigenvalue = 1e-4f,
        float convergenceThreshold = 0.01f)
    {
        if (image1.Width != image2.Width ||
            image1.Height != image2.Height)
            throw new ArgumentException(
                "Images must have identical dimensions.");

        if (windowSize < 3 || windowSize % 2 == 0)
            throw new ArgumentException(
                "Window size must be odd and at least 3.");

        if (iterations < 1)
            throw new ArgumentException(
                "Iterations must be at least 1.");

        if (gaussianSigma <= 0 || windowSigma <= 0)
            throw new ArgumentException(
                "Gaussian sigma values must be positive.");

        if (minEigenvalue < 0 ||
            convergenceThreshold < 0)
            throw new ArgumentException(
                "Thresholds cannot be negative.");

        int width = image1.Width;
        int height = image1.Height;
        int length = width * height;

        int radius = windowSize / 2;

        // --------------------------------------------------------
        // Convert images
        // --------------------------------------------------------

        CVImage grey1 = CVConvert.ConvertChannelFormat(
            image1, CVChannelFormat.CV_Grayscale);

        CVImage grey2 = CVConvert.ConvertChannelFormat(
            image2, CVChannelFormat.CV_Grayscale);

        CVImage float1 = CVConvert.ConvertDataFormat(
            grey1, CVDataFormat.CV_F32);

        CVImage float2 = CVConvert.ConvertDataFormat(
            grey2, CVDataFormat.CV_F32);

        // --------------------------------------------------------
        // Gaussian smoothing
        // --------------------------------------------------------

        int gaussianRadius =
            (int)Math.Ceiling(3.0f * gaussianSigma);

        CVImage smooth1 = CVBlur.GaussianBlur(
            float1, gaussianRadius, gaussianSigma);

        CVImage smooth2 = CVBlur.GaussianBlur(
            float2, gaussianRadius, gaussianSigma);

        Span<float> buffer1 = smooth1.BufferAs<float>();
        Span<float> buffer2 = smooth2.BufferAs<float>();

        // --------------------------------------------------------
        // Precompute spatial gradients
        // --------------------------------------------------------

        float[] ix1 = new float[length];
        float[] iy1 = new float[length];

        float[] ix2 = new float[length];
        float[] iy2 = new float[length];

        CalculateGradients(
            buffer1, width, height,
            ix1, iy1);

        CalculateGradients(
            buffer2, width, height,
            ix2, iy2);

        // --------------------------------------------------------
        // Gaussian window weights
        // --------------------------------------------------------

        float[] weights = CreateWindowWeights(
            windowSize, windowSigma);

        // --------------------------------------------------------
        // Output
        // --------------------------------------------------------

        CVImage flow = CVImage.Create(
            width,
            height,
            CVDataFormat.CV_F32,
            CVChannelFormat.CV_RG);

        Span<float> bufferFlow = flow.BufferAs<float>();

        float thresholdSquared =
            convergenceThreshold * convergenceThreshold;

        // --------------------------------------------------------
        // Lucas-Kanade
        // --------------------------------------------------------

        for (int y = radius + 1;
            y < height - radius - 1; y++)
        {
            int row = y * width;

            for (int x = radius + 1;
                x < width - radius - 1; x++)
            {
                float u = 0;
                float v = 0;

                bool valid = true;

                for (int iteration = 0;
                    iteration < iterations;
                    iteration++)
                {
                    float sumXX = 0;
                    float sumXY = 0;
                    float sumYY = 0;

                    float sumXT = 0;
                    float sumYT = 0;

                    // --------------------------------------------
                    // Build normal equations
                    // --------------------------------------------

                    for (int wy = -radius;
                        wy <= radius; wy++)
                    {
                        int py = y + wy;
                        int pyOffset = py * width;

                        int weightOffset =
                            (wy + radius) * windowSize;

                        for (int wx = -radius;
                            wx <= radius; wx++)
                        {
                            int px = x + wx;
                            int index = pyOffset + px;

                            float qx = px + u;
                            float qy = py + v;

                            // Temporal gradient
                            float warped = SampleBilinear(
                                buffer2, width, height,
                                qx, qy);

                            float gt = warped - buffer1[index];

                            // Image 1 gradients (precomputed)
                            float gx1 = ix1[index];
                            float gy1 = iy1[index];

                            // Image 2 gradients (precomputed)
                            float gx2 = SampleBilinear(
                                ix2, width, height,
                                qx, qy);

                            float gy2 = SampleBilinear(
                                iy2, width, height,
                                qx, qy);

                            // Average gradients
                            float gx = (gx1 + gx2) * 0.5f;
                            float gy = (gy1 + gy2) * 0.5f;

                            float weight =
                                weights[weightOffset + wx + radius];

                            sumXX += weight * gx * gx;
                            sumXY += weight * gx * gy;
                            sumYY += weight * gy * gy;

                            sumXT += weight * gx * gt;
                            sumYT += weight * gy * gt;
                        }
                    }

                    // --------------------------------------------
                    // Minimum eigenvalue
                    // --------------------------------------------

                    float trace = sumXX + sumYY;

                    float diff = sumXX - sumYY;

                    float discriminant = MathF.Sqrt(
                        diff * diff + 4.0f * sumXY * sumXY);

                    float lambdaMin =
                        0.5f * (trace - discriminant);

                    if (lambdaMin < minEigenvalue)
                    {
                        valid = false;
                        break;
                    }

                    // --------------------------------------------
                    // Solve linear system
                    // --------------------------------------------

                    float determinant =
                        sumXX * sumYY - sumXY * sumXY;

                    if (determinant <= 0)
                    {
                        valid = false;
                        break;
                    }

                    float invDet = 1.0f / determinant;

                    float du =
                        (-sumYY * sumXT +
                        sumXY * sumYT) * invDet;

                    float dv =
                        (sumXY * sumXT -
                        sumXX * sumYT) * invDet;

                    u += du;
                    v += dv;

                    // --------------------------------------------
                    // Convergence
                    // --------------------------------------------

                    if (du * du + dv * dv <
                        thresholdSquared)
                        break;
                }

                // --------------------------------------------
                // Store flow
                // --------------------------------------------

                int indexFlow = row + x;

                if (valid)
                {
                    bufferFlow[indexFlow] = u;
                    bufferFlow[indexFlow + length] = v;
                }
            }
        }

        return flow;
    }
}
