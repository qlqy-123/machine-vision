#include <opencv2/opencv.hpp>
#include <iostream>
using namespace cv;
using namespace std;

// Gamma矫正函数
Mat gammaCorrection(const Mat& src, double gamma)
{
    Mat lookUpTable(1, 256, CV_8U);
    uchar* p = lookUpTable.ptr();
    for (int i = 0; i < 256; ++i)
    {
        // 归一化 -> gamma变换 -> 映射回0~255
        p[i] = saturate_cast<uchar>(pow(i / 255.0, gamma) * 255.0);
    }
    Mat dst;
    LUT(src, lookUpTable, dst);
    return dst;
}

int main()
{
    // 你的图片路径
    Mat src = imread(R"(E:\cyuyanchengshe\gamma2-隐藏信息\1235.png)");

    double gamma = 0.4;   
    Mat result = gammaCorrection(src, gamma);

    imshow("原图", src);
    imshow("Gamma矫正结果 gamma=" + to_string(gamma), result);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
