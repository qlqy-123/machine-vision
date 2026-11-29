#include <opencv2/opencv.hpp>
#include <iostream>
using namespace cv;
using namespace std;

int main()
{
    // 1. 读取原图
    Mat src = imread("C:/Users/yj/Desktop/3916.jpg");
    if (src.empty())
    {
        cout << "图片读取失败！请检查路径" << endl;
        return -1;
    }

    // 2. 灰度化、滤波、边缘检测（按你指定的参数）
    Mat gray, blurred, edge;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, blurred, Size(3, 3), 1);
    Canny(blurred, edge, 80, 200);

    // 增加膨胀，让外轮廓更连续，减少碎边干扰
    Mat kernel = getStructuringElement(MORPH_RECT, Size(3, 3));
    dilate(edge, edge, kernel, Point(-1, -1), 1);

    // 3. 查找最大轮廓，得到零件旋转外接矩形
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(edge.clone(), contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    int maxIndex = 0;
    double maxArea = 0;
    for (int i = 0; i < contours.size(); i++)
    {
        double area = contourArea(contours[i]);
        if (area > maxArea)
        {
            maxArea = area;
            maxIndex = i;
        }
    }

    RotatedRect minRect = minAreaRect(contours[maxIndex]);
    Point2f rectPoints[4];
    minRect.points(rectPoints);

    // 4. 找出两条长边对应的边
    double side01 = norm(rectPoints[1] - rectPoints[0]);
    double side12 = norm(rectPoints[2] - rectPoints[1]);

    Point2f longEdge1Start, longEdge1End;
    Point2f longEdge2Start, longEdge2End;

    if (side01 > side12)
    {
        longEdge1Start = rectPoints[0];
        longEdge1End = rectPoints[1];
        longEdge2Start = rectPoints[3];
        longEdge2End = rectPoints[2];
    }
    else
    {
        longEdge1Start = rectPoints[1];
        longEdge1End = rectPoints[2];
        longEdge2Start = rectPoints[0];
        longEdge2End = rectPoints[3];
    }

    // 5. 延长两条长边，像老师截图里一样贯穿画面
    Point2f direction = longEdge1End - longEdge1Start;
    float dx = direction.x;
    float dy = direction.y;
    float length = sqrt(dx * dx + dy * dy);
    dx /= length;
    dy /= length;

    float extend = 2000;

    Point line1Start(longEdge1Start.x - dx * extend, longEdge1Start.y - dy * extend);
    Point line1End(longEdge1End.x + dx * extend, longEdge1End.y + dy * extend);

    Point line2Start(longEdge2Start.x - dx * extend, longEdge2Start.y - dy * extend);
    Point line2End(longEdge2End.x + dx * extend, longEdge2End.y + dy * extend);

    // 6. 在原图副本上画两条黄色直线
    Mat srcWithLines = src.clone();
    line(srcWithLines, line1Start, line1End, Scalar(0, 255, 255), 2);
    line(srcWithLines, line2Start, line2End, Scalar(0, 255, 255), 2);

    // 7. WINDOW_AUTOSIZE：窗口跟随原图尺寸，不会拉伸变形！
    namedWindow("canny", WINDOW_AUTOSIZE);
    namedWindow("src", WINDOW_AUTOSIZE);

    imshow("canny", edge);
    imshow("src", srcWithLines);

    moveWindow("canny", 100, 100);
    moveWindow("src", 600, 100);

    waitKey(0);
    destroyAllWindows();

    return 0;
}