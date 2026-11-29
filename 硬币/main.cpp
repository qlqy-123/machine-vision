
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

using namespace cv;
using namespace std;

int main() {
    // 1. 读取图像
    Mat src = imread("C:/Users/yj/Desktop/2183.png");

    // 2. 转换为灰度图
    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);

    // 3. 高斯模糊去噪 (减少背景和硬币表面的噪点)
    Mat blurred;
    GaussianBlur(gray, blurred, Size(5, 5), 0);

    // 4. 二值化处理
    // 由于背景较暗，硬币较亮，使用 THRESH_BINARY 配合 OTSU 自动寻找最佳阈值
    Mat binary;
    threshold(blurred, binary, 0, 255, THRESH_BINARY | THRESH_OTSU);

    // 5. 形态学操作 (闭运算：先膨胀后腐蚀)
    // 目的是填补硬币内部可能因为反光造成的黑洞，并使边缘更平滑
    Mat morph;
    Mat kernel = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(binary, morph, MORPH_CLOSE, kernel);

    // 6. 查找轮廓
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(morph, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    // 7. 过滤并统计硬币
    int coinCount = 0;
    Mat result = src.clone(); // 用于绘制结果

    for (size_t i = 0; i < contours.size(); i++) {
        // 计算轮廓面积
        double area = contourArea(contours[i]);

        // 过滤掉太小或太大的噪声轮廓 (面积阈值需根据实际图片分辨率微调)
        // 假设硬币面积在 1000 到 100000 像素之间
        if (area > 1000 && area < 100000) {
            // 可选：计算圆形度过滤非圆物体
            double perimeter = arcLength(contours[i], true);
            double circularity = 4 * CV_PI * area / (perimeter * perimeter);

            if (circularity > 0.7) { // 圆形度接近1说明是圆
                coinCount++;
                // 绘制轮廓
                drawContours(result, contours, (int)i, Scalar(0, 0, 255), 2);
                // 获取轮廓中心点并标记数字
                Moments m = moments(contours[i]);
                if (m.m00 != 0) {
                    int cx = int(m.m10 / m.m00);
                    int cy = int(m.m01 / m.m00);
                    putText(result, to_string(coinCount), Point(cx - 10, cy + 10),
                        FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0, 255, 0), 2);
                }
            }
        }
    }

    // 输出结果
    cout << "识别到的硬币个数: " << coinCount << endl;

    // 8. 显示结果
    imshow("Original", src);
    imshow("Binary", binary);
    imshow("Result", result);
    waitKey(0);

    return 0;
}