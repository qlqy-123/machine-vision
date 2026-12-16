#include <opencv2/opencv.hpp>
#include <vector>
using namespace cv;
using namespace std;

// BGR三通道分别均衡（作业常用）
Mat equalizeHistBGR(const Mat& src)
{
    if (src.empty()) return Mat();
    if (src.channels() == 1)
    {
        Mat dst;
        equalizeHist(src, dst);
        return dst;
    }
    else if (src.channels() == 3)
    {
        vector<Mat> chs;
        split(src, chs);
        equalizeHist(chs[0], chs[0]);
        equalizeHist(chs[1], chs[1]);
        equalizeHist(chs[2], chs[2]);
        Mat dst;
        merge(chs, dst);
        return dst;
    }
    return Mat();
}

// YCrCb 仅均衡亮度通道，色彩更自然
Mat equalizeHistColorY(const Mat& src)
{
    if (src.empty()) return Mat();
    if (src.channels() == 1)
    {
        Mat dst;
        equalizeHist(src, dst);
        return dst;
    }
    Mat ycrcb;
    cvtColor(src, ycrcb, COLOR_BGR2YCrCb);
    vector<Mat> chs;
    split(ycrcb, chs);
    equalizeHist(chs[0], chs[0]);
    merge(chs, ycrcb);
    Mat dst;
    cvtColor(ycrcb, dst, COLOR_YCrCb2BGR);
    return dst;
}

int main()
{
    // 你的图片路径
    Mat src = imread(R"(E:\cyuyanchengshe\直方图均衡\1234.png)");

    Mat res1 = equalizeHistBGR(src);
    Mat res2 = equalizeHistColorY(src);

    imshow("原图", src);
    imshow("BGR分通道均衡", res1);
    imshow("Y通道均衡", res2);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
