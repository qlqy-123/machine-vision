#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>

using namespace cv;

int main()
{
    // 读取指定路径图片
    Mat srcImg = imread("C:/Users/yj/Desktop/3914.png", IMREAD_COLOR);

    // 裁切边缘一圈，消除外围黑边对检测的干扰
    Mat cropImg = srcImg(Rect(5, 5, srcImg.cols - 10, srcImg.rows - 10)).clone();

    // 灰度转换 + 阈值反向提取照片主体区域（背景为白色）
    Mat grayImg, binMask;
    cvtColor(cropImg, grayImg, COLOR_BGR2GRAY);
    threshold(grayImg, binMask, 240, 255, THRESH_BINARY_INV);

    // 构造结构元，先后执行闭运算、开运算，填充孔洞同时去除细碎噪点
    Mat se = getStructuringElement(MORPH_RECT, Size(15, 15));
    morphologyEx(binMask, binMask, MORPH_CLOSE, se);
    morphologyEx(binMask, binMask, MORPH_OPEN, se);

    // 查找所有外部轮廓，选出面积最大的轮廓
    std::vector<std::vector<Point>> contourList;
    findContours(binMask, contourList, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    auto maxContour = std::max_element(contourList.begin(), contourList.end(),
        [](const std::vector<Point>& a, const std::vector<Point>& b) {
            return contourArea(a) < contourArea(b);
        });

    // 获取最大轮廓的最小外接旋转矩形，得到倾斜角度
    RotatedRect boxRect = minAreaRect(*maxContour);
    float tiltAngle = boxRect.angle;

    // 角度映射：把 [-90,0) 区间规整到 [-45,45]，保证旋转方向正确
    if (tiltAngle < -45)
    {
        tiltAngle += 90;
    }
    std::cout << "识别得到倾斜角度：" << tiltAngle << " °" << std::endl;

    // 计算旋转矩阵，以图像中心为旋转中心
    int imgW = cropImg.cols;
    int imgH = cropImg.rows;
    Mat rotateMat = getRotationMatrix2D(Point2f(imgW / 2.0f, imgH / 2.0f), tiltAngle, 1.0);

    // 执行仿射旋转，空白区域填充白色
    Mat rotateResult;
    warpAffine(cropImg, rotateResult, rotateMat, Size(imgW, imgH),
        INTER_LINEAR, BORDER_CONSTANT, Scalar(255, 255, 255));

    // 对旋转后的图再次提取主体，用来裁剪外围白边
    Mat gray2, mask2;
    cvtColor(rotateResult, gray2, COLOR_BGR2GRAY);
    threshold(gray2, mask2, 240, 255, THRESH_BINARY_INV);
    morphologyEx(mask2, mask2, MORPH_CLOSE, se);

    std::vector<std::vector<Point>> contourList2;
    findContours(mask2, contourList2, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    auto maxContour2 = std::max_element(contourList2.begin(), contourList2.end(),
        [](const std::vector<Point>& a, const std::vector<Point>& b) {
            return contourArea(a) < contourArea(b);
        });

    // 根据包围盒裁切，得到最终校正图
    Mat finalImg = rotateResult(boundingRect(*maxContour2)).clone();

    // 窗口展示原图与校正结果
    imshow("Original Picture", srcImg);
    imshow("Corrected Picture", finalImg);

    waitKey(0);
    destroyAllWindows();
    return 0;
}