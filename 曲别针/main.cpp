#include <opencv2/opencv.hpp>
#include <iostream>
using namespace cv;
using namespace std;

int main()
{
    Mat src = imread("C:/Users/yj/Desktop/2181.png");
    imshow("原图", src);

    Mat gray;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, gray, Size(3, 3), 1.2);

    Mat binary;
    threshold(gray, binary, 0, 255, THRESH_BINARY_INV + THRESH_OTSU);
    imshow("二值图", binary);

    Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    Mat morph;
    morphologyEx(binary, morph, MORPH_OPEN, kernel, Point(-1, -1), 1);
    morphologyEx(morph, morph, MORPH_CLOSE, kernel, Point(-1, -1), 2);
    imshow("形态学处理后", morph);

    Mat labels, stats, centroids;
    int numLabels = connectedComponentsWithStats(morph, labels, stats, centroids, 8, CV_32S);

    int count = 0;
    Mat result = src.clone();
    const int minArea = 120;
    // 曲别针的外接矩形不会是极端细长的，设置长宽比阈值
    const float maxRatio = 4.0f; // 最大允许 长/宽 或者 宽/高 =4，超过判定为边缘长条噪点

    for (int i = 1; i < numLabels; i++)
    {
        int area = stats.at<int>(i, CC_STAT_AREA);
        int x = stats.at<int>(i, CC_STAT_LEFT);
        int y = stats.at<int>(i, CC_STAT_TOP);
        int w = stats.at<int>(i, CC_STAT_WIDTH);
        int h = stats.at<int>(i, CC_STAT_HEIGHT);

        // ===== 新增过滤：面积过滤 + 长宽比过滤 =====
        float ratio = (float)max(w, h) / min(w, h);
        if (area > minArea && ratio < maxRatio)
        {
            count++;
            rectangle(result, Rect(x, y, w, h), Scalar(0, 255, 0), 2);
            putText(result, to_string(count), Point(x, y - 5), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 0, 255), 2);
        }
    }

    cout << "曲别针总数：" << count << endl;
    imshow("计数结果", result);

    waitKey(0);
    destroyAllWindows();
    return 0;
}
