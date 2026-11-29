#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <vector>
#include <algorithm>

using namespace cv;
using namespace std;

struct Seg {
    Point2f p1, p2;
    double angle;      // [0, PI)
    double rho;
    bool isHorizontal; // 标记是否是水平线
};

int main(int argc, char** argv)
{
    string path = "C:/Users/yj/Desktop/3916.jpg";
    Mat src = imread(path, IMREAD_COLOR);
    if (src.empty()) {
        cerr << "无法读取图像: " << path << endl;
        return -1;
    }

    Mat gray, blur, edges;
    cvtColor(src, gray, COLOR_BGR2GRAY);
    GaussianBlur(gray, blur, Size(3, 3), 0);
    Canny(blur, edges, 30, 100);

    vector<Vec4i> lines;
    HoughLinesP(edges, lines, 1, CV_PI / 180, 8, 8, 4);

    vector<Seg> segs;
    for (const Vec4i& l : lines) {
        double len = hypot(l[2] - l[0], l[3] - l[1]);
        if (len < 8) continue;

        Seg s;
        s.p1 = Point2f(l[0], l[1]);
        s.p2 = Point2f(l[2], l[3]);
        s.angle = atan2(l[3] - l[1], l[2] - l[0]);
        if (s.angle < 0) s.angle += CV_PI;

        // 判断水平：角度接近0或PI，±15°范围
        double angDeg = s.angle * 180 / CV_PI;
        s.isHorizontal = (angDeg < 15 || angDeg > 165);

        double nx = cos(s.angle + CV_PI / 2);
        double ny = sin(s.angle + CV_PI / 2);
        s.rho = s.p1.x * nx + s.p1.y * ny;

        segs.push_back(s);
    }

    // 共线分组，放宽阈值
    sort(segs.begin(), segs.end(), [](const Seg& a, const Seg& b) { return a.angle < b.angle; });
    vector<vector<Seg>> groups;
    for (const Seg& s : segs) {
        bool placed = false;
        for (auto& g : groups) {
            double da = abs(s.angle - g.front().angle);
            if (da < 10 * CV_PI / 180 && abs(s.rho - g.front().rho) < 4) {
                g.push_back(s);
                placed = true;
                break;
            }
        }
        if (!placed) groups.push_back({ s });
    }

    vector<Point2f> edgePts;
    findNonZero(edges, edgePts);
    int drawn = 0;

    for (const auto& g : groups) {
        // 组角度
        double avgAngle = 0;
        for (auto& seg : g) avgAngle += seg.angle;
        avgAngle /= g.size();
        double angDeg = avgAngle * 180 / CV_PI;

        // ========== 核心过滤规则 ==========
        // 1. 水平线：全部保留（外框上下、内框两条横线）
        bool groupHorizontal = (angDeg < 15 || angDeg > 165);
        // 2. 竖线：只保留【外框右侧竖线】，过滤内部竖线
        bool groupVertical = (angDeg > 75 && angDeg < 105);
        // 竖线判断：这个组线段平均x坐标要很大（图片靠右，就是外框右边）
        bool isRightOuterVertical = false;
        if (groupVertical)
        {
            double meanX = 0;
            int cnt = 0;
            for (auto& seg : g)
            {
                meanX += seg.p1.x + seg.p2.x;
                cnt += 2;
            }
            meanX /= cnt;
            // 图像宽度的 0.75 以后，认为是最右侧外竖线，你可以微调这个0.75
            isRightOuterVertical = (meanX > src.cols * 0.75);
        }
        // 不满足：水平线 或者 右侧外竖线 → 直接跳过这个组
        if (!groupHorizontal && !isRightOuterVertical)
            continue;
        // ===================================

        double angle = 0, rho = 0, tMin = 1e9, tMax = -1e9;
        for (const auto& s : g) { angle += s.angle; rho += s.rho; }
        angle /= g.size();
        rho /= g.size();
        double nx = -sin(angle), ny = cos(angle);
        double dx = cos(angle), dy = sin(angle);
        for (const auto& s : g) {
            for (const Point2f& p : { s.p1, s.p2 }) {
                double t = p.x * dx + p.y * dy;
                tMin = min(tMin, t);
                tMax = max(tMax, t);
            }
        }

        vector<Point2f> pts;
        for (const Point2f& p : edgePts) {
            double dist = abs(p.x * nx + p.y * ny - rho);
            double t = p.x * dx + p.y * dy;
            if (dist < 2.0 && t > tMin - 5 && t < tMax + 5) pts.push_back(p);
        }
        if (pts.size() < 3) continue;

        Vec4f fit;
        fitLine(pts, fit, DIST_L2, 0, 0.01, 0.01);
        double vx = fit[0], vy = fit[1], x0 = fit[2], y0 = fit[3];

        double fMin = 1e9, fMax = -1e9;
        for (const Point2f& p : pts) {
            double t = (p.x - x0) * vx + (p.y - y0) * vy;
            fMin = min(fMin, t);
            fMax = max(fMax, t);
        }
        Point q1(cvRound(x0 + fMin * vx), cvRound(y0 + fMin * vy));
        Point q2(cvRound(x0 + fMax * vx), cvRound(y0 + fMax * vy));
        line(src, q1, q2, Scalar(0, 255, 255), 1, LINE_AA);
        drawn++;
    }

    imshow("src", src);
    waitKey(0);
    return 0;
}