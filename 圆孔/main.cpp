#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>

using namespace cv;
using namespace std;

int main()
{
    Mat src = imread("C:/Users/yj/Desktop/2182.png");
    if (src.empty())
    {
        cout << "图片读取失败！" << endl;
        return -1;
    }

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(5, 5), 2, 2);

    vector<Vec3f> circles;
    HoughCircles(
        gray,
        circles,
        HOUGH_GRADIENT,
        1,
        30,
        80,
        15,
        12,
        40
    );

    // 按圆心 x+y 排序，保持序号稳定
    sort(circles.begin(), circles.end(), [](const Vec3f& a, const Vec3f& b) {
        return (a[0] + a[1]) < (b[0] + b[1]);
        });

    int count = 0;

    for (size_t i = 0; i < circles.size(); i++)
    {
        Vec3f c = circles[i];
        Point center(cvRound(c[0]), cvRound(c[1]));
        int r = cvRound(c[2]);

        bool isComplete = (center.x - r > 5 && center.x + r < src.cols - 5 &&
            center.y - r > 5 && center.y + r < src.rows - 5);
        if (!isComplete) continue;

        count++;

        cout << "第" << count << "个圆孔：圆心(" << center.x << "," << center.y << "), 半径=" << r << endl;

        // 画圆心标记
        circle(src, center, 1, Scalar(0, 0, 255), 2);

        // 画圆孔外框
        circle(src, center, r, Scalar(0, 255, 0), 2);

        // 数字放在圆心，放大显示
        string numText = to_string(count);

        // 让文字居中：通过文字尺寸计算基线偏移
        int fontFace = FONT_HERSHEY_SIMPLEX;
        double fontScale = 0.8;     // 字号比之前放大
        int thickness = 2;          // 加粗，更清楚
        int baseline = 0;

        Size textSize = getTextSize(numText, fontFace, fontScale, thickness, &baseline);

        Point textOrg(center.x - textSize.width / 2,
            center.y + textSize.height / 2);

        putText(src,
            numText,
            textOrg,
            fontFace,
            fontScale,
            Scalar(0, 0, 255),
            thickness);
    }

    cout << "\n一共识别到完整圆孔数量：" << count << endl;

    imshow("圆孔识别结果", src);
    waitKey(0);
    destroyAllWindows();

    return 0;
}