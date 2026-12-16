#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>
using namespace cv;

// 方法1：直接遍历每个像素计算 gamma
Mat gammaDirect(const Mat& src, double gamma)
{
    CV_Assert(src.type() == CV_8UC1 || src.type() == CV_8UC3);
    Mat dst = src.clone();

    for (int y = 0; y < src.rows; ++y)
    {
        for (int x = 0; x < src.cols; ++x)
        {
            if (src.channels() == 1)
            {
                uchar v = src.at<uchar>(y, x);
                double norm = v / 255.0;
                double res = pow(norm, gamma);
                dst.at<uchar>(y, x) = static_cast<uchar>(saturate_cast<uchar>(res * 255.0));
            }
            else
            {
                Vec3b bgr = src.at<Vec3b>(y, x);
                for (int c = 0; c < 3; c++)
                {
                    double norm = bgr[c] / 255.0;
                    double res = pow(norm, gamma);
                    dst.at<Vec3b>(y, x)[c] = static_cast<uchar>(saturate_cast<uchar>(res * 255.0));
                }
            }
        }
    }
    return dst;
}

// 方法2：查表法 LUT
Mat gammaLUT(const Mat& src, double gamma)
{
    CV_Assert(src.type() == CV_8UC1 || src.type() == CV_8UC3);
    std::vector<uchar> lut(256);
    for (int i = 0; i < 256; ++i)
    {
        double norm = i / 255.0;
        double out = pow(norm, gamma);
        lut[i] = static_cast<uchar>(saturate_cast<uchar>(out * 255.0));
    }
    Mat dst;
    LUT(src, lut, dst);
    return dst;
}

int main()
{
    // 路径：Windows 用双反斜杠
    Mat img = imread("E:/cyuyanchengshe/gamma1/1234.png");

    double gamma1 = 0.4;  // <1 提亮
    double gamma2 = 1.0;  // 原图
    double gamma3 = 2.2;  // >1 变暗

    Mat res_light = gammaLUT(img, gamma1);
    Mat res_mid = gammaLUT(img, gamma2);
    Mat res_dark = gammaLUT(img, gamma3);

    imshow("gamma < 1 提亮", res_light);
    imshow("gamma = 1 原图", res_mid);
    imshow("gamma > 1 变暗", res_dark);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
