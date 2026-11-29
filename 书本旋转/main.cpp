// 书本竖版校正：检测旋转角度并通过仿射变换扶正，最终顺时针旋转90度显示
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>

using namespace cv;

int main()
{
    // 读取目标图片
    Mat src = imread("C:/Users/yj/Desktop/2913.jpg", IMREAD_COLOR);

    // 先裁掉图像边缘，避免桌面边缘或黑边干扰书本轮廓检测
    int margin = 8;
    Mat workImg = src(Rect(margin, margin, src.cols - 2 * margin, src.rows - 2 * margin)).clone();

    // 转灰度图，利用蓝白封面与桌面的差异提取书本区域
    Mat gray, binImg;
    cvtColor(workImg, gray, COLOR_BGR2GRAY);
    threshold(gray, binImg, 120, 255, THRESH_BINARY_INV);

    // 使用较大的矩形结构元做闭运算，把书本边缘连成一个完整区域
    Mat kernel = getStructuringElement(MORPH_RECT, Size(21, 21));
    morphologyEx(binImg, binImg, MORPH_CLOSE, kernel);

    // 查找所有外轮廓，选取面积最大的一个作为书本主体
    std::vector<std::vector<Point>> contours;
    findContours(binImg, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    auto biggest = std::max_element(contours.begin(), contours.end(),
        [](const std::vector<Point>& a, const std::vector<Point>& b) {
            return contourArea(a) < contourArea(b);
        });

    // 对最大轮廓求最小外接旋转矩形，从中提取书本倾斜角
    RotatedRect rotatedBox = minAreaRect(*biggest);
    float rotateAngle = rotatedBox.angle;

    // 将角度归一化到更直观的 [-45, 45) 区间，避免旋转方向偏差过大
    if (rotateAngle < -45)
    {
        rotateAngle += 90;
    }
    std::cout << "书本检测到的旋转角度：" << rotateAngle << " 度" << std::endl;

    // 以工作图中心为旋转中心，生成二维旋转矩阵
    int cx = workImg.cols / 2;
    int cy = workImg.rows / 2;
    Mat affineMat = getRotationMatrix2D(Point2f(cx, cy), rotateAngle, 1.0);

    // 执行旋转变换，旋转后的空白区域用白色填充，避免出现黑边
    Mat rotatedImg;
    warpAffine(workImg, rotatedImg, affineMat, workImg.size(),
        INTER_LINEAR, BORDER_CONSTANT, Scalar(255, 255, 255));

    // 再次对旋转后的图像做二值化，定位已经扶正的书本外框
    Mat gray2, binImg2;
    cvtColor(rotatedImg, gray2, COLOR_BGR2GRAY);
    threshold(gray2, binImg2, 120, 255, THRESH_BINARY_INV);
    morphologyEx(binImg2, binImg2, MORPH_CLOSE, kernel);

    // 重新寻找最大外轮廓，并用其轴向包围盒作为最终裁切区域
    std::vector<std::vector<Point>> contours2;
    findContours(binImg2, contours2, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    auto biggest2 = std::max_element(contours2.begin(), contours2.end(),
        [](const std::vector<Point>& a, const std::vector<Point>& b) {
            return contourArea(a) < contourArea(b);
        });

    // 裁掉多余白边，得到书本旋正结果
    Mat resultImg = rotatedImg(boundingRect(*biggest2)).clone();

    // 判断当前书本是横版还是竖版：宽大于高则顺时针旋转90度，使其变为竖版
    if (resultImg.cols > resultImg.rows)
    {
        Mat verticalImg;
        rotate(resultImg, verticalImg, ROTATE_90_CLOCKWISE);
        resultImg = verticalImg;
    }

    // 显示原图与竖版校正结果，不保存任何图片
    imshow("Book Original", src);
    imshow("Book Straightened Vertical", resultImg);

    waitKey(0);
    destroyAllWindows();
    return 0;
}