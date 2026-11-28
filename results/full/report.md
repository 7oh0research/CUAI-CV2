# VTC prune-bench report (full)
model: `llava-hf/llava-1.5-7b-hf` | methods: random, pool2d, visionzip, divprune, fastv, pdrop, dart | budgets: [144, 64, 36]

## 1. Controls and blind filter (H3 premise)
blind = solved by vanilla under both `blank` and `noimage`. Benchmarks with blind_frac >= 0.1 enter the ranking test.

| bench       |    n |   chance |   acc_image |   acc_blank |   acc_noimage |    LPR |     p |   blind_frac |   parse_ok | in_rank_test   |
|:------------|-----:|---------:|------------:|------------:|--------------:|-------:|------:|-------------:|-----------:|:---------------|
| ai2d        | 2000 |    0.250 |       0.539 |       0.488 |         0.499 |  0.862 | 0.000 |        0.412 |      1.000 | True           |
| chartqa     | 2000 |    0.000 |       0.188 |       0.113 |         0.122 |  0.651 | 0.000 |        0.095 |      1.000 | False          |
| gqa         | 2000 |    0.000 |       0.597 |       0.353 |         0.376 |  0.629 | 0.000 |        0.266 |      1.000 | True           |
| mmbench     | 2000 |    0.267 |       0.720 |       0.365 |         0.357 |  0.201 | 0.000 |        0.267 |      1.000 | True           |
| mme         | 2374 |    0.500 |       0.784 |       0.502 |         0.519 |  0.067 | 0.034 |        0.229 |      1.000 | True           |
| mmstar      | 1500 |    0.250 |       0.332 |       0.235 |         0.223 | -0.325 | 0.993 |        0.134 |      0.999 | True           |
| ocrbench    | 1000 |    0.000 |       0.201 |       0.023 |         0.009 |  0.045 | 0.000 |        0.008 |      1.000 | False          |
| pope        | 3000 |    0.500 |       0.846 |       0.506 |         0.506 |  0.018 | 0.250 |        0.276 |      1.000 | True           |
| realworldqa |  765 |    0.143 |       0.561 |       0.382 |         0.421 |  0.665 | 0.000 |        0.271 |      1.000 | True           |
| scienceqa   | 2017 |    0.355 |       0.661 |       0.636 |         0.630 |  0.898 | 0.000 |        0.561 |      1.000 | True           |
| seedbench   | 2000 |    0.250 |       0.647 |       0.337 |         0.371 |  0.305 | 0.000 |        0.247 |      1.000 | True           |
| textvqa     | 2000 |    0.000 |       0.469 |       0.052 |         0.083 |  0.177 | 0.000 |        0.039 |      1.000 | False          |
| vizwiz      | 2000 |    0.000 |       0.543 |       0.508 |         0.509 |  0.937 | 0.000 |        0.472 |      1.000 | True           |

## 2. Retention (acc / vanilla acc on the same subset)

| bench       |   budget | method    |   all |   nonblind |
|:------------|---------:|:----------|------:|-----------:|
| ai2d        |       36 | dart      | 0.969 |      0.772 |
| ai2d        |       36 | divprune  | 0.990 |      0.903 |
| ai2d        |       36 | fastv     | 0.944 |      0.793 |
| ai2d        |       36 | pdrop     | 0.953 |      0.775 |
| ai2d        |       36 | pool2d    | 0.963 |      0.675 |
| ai2d        |       36 | random    | 1.004 |      0.853 |
| ai2d        |       36 | visionzip | 0.975 |      0.942 |
| ai2d        |       64 | dart      | 0.964 |      0.806 |
| ai2d        |       64 | divprune  | 0.993 |      0.911 |
| ai2d        |       64 | fastv     | 0.962 |      0.872 |
| ai2d        |       64 | pdrop     | 0.964 |      0.846 |
| ai2d        |       64 | pool2d    | 0.977 |      0.730 |
| ai2d        |       64 | random    | 1.003 |      0.885 |
| ai2d        |       64 | visionzip | 1.010 |      1.026 |
| ai2d        |      144 | dart      | 0.961 |      0.851 |
| ai2d        |      144 | divprune  | 0.983 |      0.927 |
| ai2d        |      144 | fastv     | 0.988 |      0.945 |
| ai2d        |      144 | pdrop     | 0.970 |      0.887 |
| ai2d        |      144 | pool2d    | 0.980 |      0.827 |
| ai2d        |      144 | random    | 0.994 |      0.916 |
| ai2d        |      144 | visionzip | 1.003 |      0.997 |
| chartqa     |       36 | dart      | 0.808 |      0.629 |
| chartqa     |       36 | divprune  | 0.872 |      0.748 |
| chartqa     |       36 | fastv     | 0.701 |      0.429 |
| chartqa     |       36 | pdrop     | 0.680 |      0.395 |
| chartqa     |       36 | pool2d    | 0.640 |      0.286 |
| chartqa     |       36 | random    | 0.744 |      0.505 |
| chartqa     |       36 | visionzip | 0.835 |      0.667 |
| chartqa     |       64 | dart      | 0.864 |      0.743 |
| chartqa     |       64 | divprune  | 0.917 |      0.819 |
| chartqa     |       64 | fastv     | 0.797 |      0.605 |
| chartqa     |       64 | pdrop     | 0.776 |      0.576 |
| chartqa     |       64 | pool2d    | 0.664 |      0.338 |
| chartqa     |       64 | random    | 0.763 |      0.538 |
| chartqa     |       64 | visionzip | 0.909 |      0.800 |
| chartqa     |      144 | dart      | 0.933 |      0.867 |
| chartqa     |      144 | divprune  | 0.928 |      0.876 |
| chartqa     |      144 | fastv     | 0.891 |      0.810 |
| chartqa     |      144 | pdrop     | 0.904 |      0.829 |
| chartqa     |      144 | pool2d    | 0.715 |      0.448 |
| chartqa     |      144 | random    | 0.848 |      0.705 |
| chartqa     |      144 | visionzip | 0.968 |      0.929 |
| gqa         |       36 | dart      | 0.835 |      0.718 |
| gqa         |       36 | divprune  | 0.911 |      0.858 |
| gqa         |       36 | fastv     | 0.768 |      0.590 |
| gqa         |       36 | pdrop     | 0.734 |      0.532 |
| gqa         |       36 | pool2d    | 0.857 |      0.722 |
| gqa         |       36 | random    | 0.894 |      0.814 |
| gqa         |       36 | visionzip | 0.876 |      0.795 |
| gqa         |       64 | dart      | 0.864 |      0.779 |
| gqa         |       64 | divprune  | 0.940 |      0.897 |
| gqa         |       64 | fastv     | 0.834 |      0.712 |
| gqa         |       64 | pdrop     | 0.811 |      0.664 |
| gqa         |       64 | pool2d    | 0.889 |      0.776 |
| gqa         |       64 | random    | 0.937 |      0.885 |
| gqa         |       64 | visionzip | 0.925 |      0.872 |
| gqa         |      144 | dart      | 0.922 |      0.870 |
| gqa         |      144 | divprune  | 0.968 |      0.943 |
| gqa         |      144 | fastv     | 0.917 |      0.866 |
| gqa         |      144 | pdrop     | 0.912 |      0.851 |
| gqa         |      144 | pool2d    | 0.952 |      0.896 |
| gqa         |      144 | random    | 0.974 |      0.946 |
| gqa         |      144 | visionzip | 0.951 |      0.909 |
| mmbench     |       36 | dart      | 0.888 |      0.828 |
| mmbench     |       36 | divprune  | 0.936 |      0.906 |
| mmbench     |       36 | fastv     | 0.846 |      0.765 |
| mmbench     |       36 | pdrop     | 0.798 |      0.688 |
| mmbench     |       36 | pool2d    | 0.755 |      0.611 |
| mmbench     |       36 | random    | 0.927 |      0.864 |
| mmbench     |       36 | visionzip | 0.933 |      0.896 |
| mmbench     |       64 | dart      | 0.919 |      0.869 |
| mmbench     |       64 | divprune  | 0.955 |      0.932 |
| mmbench     |       64 | fastv     | 0.934 |      0.895 |
| mmbench     |       64 | pdrop     | 0.904 |      0.851 |
| mmbench     |       64 | pool2d    | 0.837 |      0.734 |
| mmbench     |       64 | random    | 0.940 |      0.897 |
| mmbench     |       64 | visionzip | 0.954 |      0.936 |
| mmbench     |      144 | dart      | 0.944 |      0.910 |
| mmbench     |      144 | divprune  | 0.968 |      0.960 |
| mmbench     |      144 | fastv     | 0.983 |      0.974 |
| mmbench     |      144 | pdrop     | 0.962 |      0.943 |
| mmbench     |      144 | pool2d    | 0.928 |      0.885 |
| mmbench     |      144 | random    | 0.977 |      0.959 |
| mmbench     |      144 | visionzip | 0.981 |      0.976 |
| mme         |       36 | dart      | 0.836 |      0.773 |
| mme         |       36 | divprune  | 0.945 |      0.946 |
| mme         |       36 | fastv     | 0.827 |      0.739 |
| mme         |       36 | pdrop     | 0.765 |      0.653 |
| mme         |       36 | pool2d    | 0.791 |      0.710 |
| mme         |       36 | random    | 0.929 |      0.921 |
| mme         |       36 | visionzip | 0.940 |      0.918 |
| mme         |       64 | dart      | 0.881 |      0.837 |
| mme         |       64 | divprune  | 0.960 |      0.973 |
| mme         |       64 | fastv     | 0.894 |      0.837 |
| mme         |       64 | pdrop     | 0.853 |      0.777 |
| mme         |       64 | pool2d    | 0.830 |      0.771 |
| mme         |       64 | random    | 0.946 |      0.944 |
| mme         |       64 | visionzip | 0.960 |      0.950 |
| mme         |      144 | dart      | 0.934 |      0.909 |
| mme         |      144 | divprune  | 0.986 |      0.991 |
| mme         |      144 | fastv     | 0.969 |      0.942 |
| mme         |      144 | pdrop     | 0.953 |      0.920 |
| mme         |      144 | pool2d    | 0.912 |      0.888 |
| mme         |      144 | random    | 0.951 |      0.945 |
| mme         |      144 | visionzip | 0.974 |      0.957 |
| mmstar      |       36 | dart      | 0.886 |      0.781 |
| mmstar      |       36 | divprune  | 0.900 |      0.803 |
| mmstar      |       36 | fastv     | 0.831 |      0.724 |
| mmstar      |       36 | pdrop     | 0.815 |      0.695 |
| mmstar      |       36 | pool2d    | 0.763 |      0.570 |
| mmstar      |       36 | random    | 0.946 |      0.827 |
| mmstar      |       36 | visionzip | 0.918 |      0.846 |
| mmstar      |       64 | dart      | 0.898 |      0.830 |
| mmstar      |       64 | divprune  | 0.916 |      0.827 |
| mmstar      |       64 | fastv     | 0.888 |      0.827 |
| mmstar      |       64 | pdrop     | 0.861 |      0.786 |
| mmstar      |       64 | pool2d    | 0.833 |      0.692 |
| mmstar      |       64 | random    | 0.988 |      0.916 |
| mmstar      |       64 | visionzip | 0.946 |      0.886 |
| mmstar      |      144 | dart      | 0.934 |      0.884 |
| mmstar      |      144 | divprune  | 0.976 |      0.941 |
| mmstar      |      144 | fastv     | 0.942 |      0.914 |
| mmstar      |      144 | pdrop     | 0.936 |      0.889 |
| mmstar      |      144 | pool2d    | 0.920 |      0.800 |
| mmstar      |      144 | random    | 0.964 |      0.895 |
| mmstar      |      144 | visionzip | 1.006 |      0.968 |
| ocrbench    |       36 | dart      | 0.607 |      0.591 |
| ocrbench    |       36 | divprune  | 0.721 |      0.710 |
| ocrbench    |       36 | fastv     | 0.458 |      0.440 |
| ocrbench    |       36 | pdrop     | 0.214 |      0.192 |
| ocrbench    |       36 | pool2d    | 0.284 |      0.264 |
| ocrbench    |       36 | random    | 0.433 |      0.409 |
| ocrbench    |       36 | visionzip | 0.786 |      0.777 |
| ocrbench    |       64 | dart      | 0.756 |      0.746 |
| ocrbench    |       64 | divprune  | 0.821 |      0.813 |
| ocrbench    |       64 | fastv     | 0.637 |      0.622 |
| ocrbench    |       64 | pdrop     | 0.328 |      0.306 |
| ocrbench    |       64 | pool2d    | 0.453 |      0.430 |
| ocrbench    |       64 | random    | 0.552 |      0.534 |
| ocrbench    |       64 | visionzip | 0.881 |      0.876 |
| ocrbench    |      144 | dart      | 0.871 |      0.865 |
| ocrbench    |      144 | divprune  | 0.876 |      0.870 |
| ocrbench    |      144 | fastv     | 0.900 |      0.896 |
| ocrbench    |      144 | pdrop     | 0.642 |      0.627 |
| ocrbench    |      144 | pool2d    | 0.607 |      0.591 |
| ocrbench    |      144 | random    | 0.692 |      0.679 |
| ocrbench    |      144 | visionzip | 0.925 |      0.922 |
| pope        |       36 | dart      | 0.816 |      0.717 |
| pope        |       36 | divprune  | 0.992 |      0.994 |
| pope        |       36 | fastv     | 0.738 |      0.602 |
| pope        |       36 | pdrop     | 0.697 |      0.541 |
| pope        |       36 | pool2d    | 0.881 |      0.823 |
| pope        |       36 | random    | 0.905 |      0.855 |
| pope        |       36 | visionzip | 0.894 |      0.836 |
| pope        |       64 | dart      | 0.867 |      0.793 |
| pope        |       64 | divprune  | 1.002 |      1.012 |
| pope        |       64 | fastv     | 0.819 |      0.723 |
| pope        |       64 | pdrop     | 0.792 |      0.679 |
| pope        |       64 | pool2d    | 0.920 |      0.875 |
| pope        |       64 | random    | 0.943 |      0.908 |
| pope        |       64 | visionzip | 0.942 |      0.906 |
| pope        |      144 | dart      | 0.915 |      0.865 |
| pope        |      144 | divprune  | 1.013 |      1.021 |
| pope        |      144 | fastv     | 0.933 |      0.890 |
| pope        |      144 | pdrop     | 0.924 |      0.875 |
| pope        |      144 | pool2d    | 0.974 |      0.956 |
| pope        |      144 | random    | 0.974 |      0.958 |
| pope        |      144 | visionzip | 0.970 |      0.952 |
| realworldqa |       36 | dart      | 0.862 |      0.719 |
| realworldqa |       36 | divprune  | 0.869 |      0.787 |
| realworldqa |       36 | fastv     | 0.802 |      0.597 |
| realworldqa |       36 | pdrop     | 0.800 |      0.578 |
| realworldqa |       36 | pool2d    | 0.758 |      0.532 |
| realworldqa |       36 | random    | 0.779 |      0.582 |
| realworldqa |       36 | visionzip | 0.883 |      0.791 |
| realworldqa |       64 | dart      | 0.888 |      0.776 |
| realworldqa |       64 | divprune  | 0.904 |      0.840 |
| realworldqa |       64 | fastv     | 0.848 |      0.684 |
| realworldqa |       64 | pdrop     | 0.839 |      0.662 |
| realworldqa |       64 | pool2d    | 0.790 |      0.597 |
| realworldqa |       64 | random    | 0.823 |      0.692 |
| realworldqa |       64 | visionzip | 0.921 |      0.863 |
| realworldqa |      144 | dart      | 0.928 |      0.852 |
| realworldqa |      144 | divprune  | 0.932 |      0.901 |
| realworldqa |      144 | fastv     | 0.939 |      0.871 |
| realworldqa |      144 | pdrop     | 0.946 |      0.871 |
| realworldqa |      144 | pool2d    | 0.834 |      0.730 |
| realworldqa |      144 | random    | 0.858 |      0.776 |
| realworldqa |      144 | visionzip | 0.951 |      0.928 |
| scienceqa   |       36 | dart      | 1.010 |      0.854 |
| scienceqa   |       36 | divprune  | 1.001 |      0.921 |
| scienceqa   |       36 | fastv     | 0.976 |      0.819 |
| scienceqa   |       36 | pdrop     | 0.994 |      0.784 |
| scienceqa   |       36 | pool2d    | 0.983 |      0.657 |
| scienceqa   |       36 | random    | 1.004 |      0.813 |
| scienceqa   |       36 | visionzip | 1.010 |      0.971 |
| scienceqa   |       64 | dart      | 1.007 |      0.937 |
| scienceqa   |       64 | divprune  | 1.000 |      0.946 |
| scienceqa   |       64 | fastv     | 1.002 |      0.971 |
| scienceqa   |       64 | pdrop     | 1.014 |      0.978 |
| scienceqa   |       64 | pool2d    | 0.983 |      0.676 |
| scienceqa   |       64 | random    | 0.987 |      0.819 |
| scienceqa   |       64 | visionzip | 1.004 |      1.010 |
| scienceqa   |      144 | dart      | 1.007 |      0.984 |
| scienceqa   |      144 | divprune  | 1.001 |      0.981 |
| scienceqa   |      144 | fastv     | 1.004 |      1.013 |
| scienceqa   |      144 | pdrop     | 1.006 |      0.997 |
| scienceqa   |      144 | pool2d    | 0.999 |      0.851 |
| scienceqa   |      144 | random    | 1.004 |      0.943 |
| scienceqa   |      144 | visionzip | 1.001 |      1.025 |
| seedbench   |       36 | dart      | 0.781 |      0.664 |
| seedbench   |       36 | divprune  | 0.887 |      0.832 |
| seedbench   |       36 | fastv     | 0.739 |      0.608 |
| seedbench   |       36 | pdrop     | 0.717 |      0.559 |
| seedbench   |       36 | pool2d    | 0.706 |      0.537 |
| seedbench   |       36 | random    | 0.842 |      0.749 |
| seedbench   |       36 | visionzip | 0.832 |      0.767 |
| seedbench   |       64 | dart      | 0.836 |      0.762 |
| seedbench   |       64 | divprune  | 0.906 |      0.874 |
| seedbench   |       64 | fastv     | 0.832 |      0.757 |
| seedbench   |       64 | pdrop     | 0.801 |      0.704 |
| seedbench   |       64 | pool2d    | 0.774 |      0.639 |
| seedbench   |       64 | random    | 0.893 |      0.836 |
| seedbench   |       64 | visionzip | 0.892 |      0.854 |
| seedbench   |      144 | dart      | 0.904 |      0.867 |
| seedbench   |      144 | divprune  | 0.955 |      0.947 |
| seedbench   |      144 | fastv     | 0.911 |      0.887 |
| seedbench   |      144 | pdrop     | 0.870 |      0.821 |
| seedbench   |      144 | pool2d    | 0.883 |      0.802 |
| seedbench   |      144 | random    | 0.920 |      0.881 |
| seedbench   |      144 | visionzip | 0.946 |      0.928 |
| textvqa     |       36 | dart      | 0.641 |      0.617 |
| textvqa     |       36 | divprune  | 0.791 |      0.774 |
| textvqa     |       36 | fastv     | 0.648 |      0.627 |
| textvqa     |       36 | pdrop     | 0.506 |      0.465 |
| textvqa     |       36 | pool2d    | 0.239 |      0.171 |
| textvqa     |       36 | random    | 0.428 |      0.383 |
| textvqa     |       36 | visionzip | 0.842 |      0.833 |
| textvqa     |       64 | dart      | 0.800 |      0.788 |
| textvqa     |       64 | divprune  | 0.840 |      0.828 |
| textvqa     |       64 | fastv     | 0.818 |      0.807 |
| textvqa     |       64 | pdrop     | 0.682 |      0.662 |
| textvqa     |       64 | pool2d    | 0.343 |      0.288 |
| textvqa     |       64 | random    | 0.527 |      0.491 |
| textvqa     |       64 | visionzip | 0.893 |      0.888 |
| textvqa     |      144 | dart      | 0.916 |      0.913 |
| textvqa     |      144 | divprune  | 0.904 |      0.897 |
| textvqa     |      144 | fastv     | 0.943 |      0.940 |
| textvqa     |      144 | pdrop     | 0.852 |      0.840 |
| textvqa     |      144 | pool2d    | 0.607 |      0.576 |
| textvqa     |      144 | random    | 0.664 |      0.642 |
| textvqa     |      144 | visionzip | 0.939 |      0.933 |
| vizwiz      |       36 | dart      | 1.049 |      0.811 |
| vizwiz      |       36 | divprune  | 1.050 |      0.866 |
| vizwiz      |       36 | fastv     | 1.002 |      0.767 |
| vizwiz      |       36 | pdrop     | 0.960 |      0.528 |
| vizwiz      |       36 | pool2d    | 0.994 |      0.506 |
| vizwiz      |       36 | random    | 1.040 |      0.745 |
| vizwiz      |       36 | visionzip | 1.032 |      0.957 |
| vizwiz      |       64 | dart      | 1.032 |      0.826 |
| vizwiz      |       64 | divprune  | 1.044 |      0.901 |
| vizwiz      |       64 | fastv     | 1.014 |      0.876 |
| vizwiz      |       64 | pdrop     | 0.985 |      0.702 |
| vizwiz      |       64 | pool2d    | 1.019 |      0.627 |
| vizwiz      |       64 | random    | 1.040 |      0.832 |
| vizwiz      |       64 | visionzip | 1.022 |      1.022 |
| vizwiz      |      144 | dart      | 1.040 |      0.935 |
| vizwiz      |      144 | divprune  | 1.038 |      0.919 |
| vizwiz      |      144 | fastv     | 1.012 |      0.953 |
| vizwiz      |      144 | pdrop     | 1.002 |      0.888 |
| vizwiz      |      144 | pool2d    | 1.068 |      0.876 |
| vizwiz      |      144 | random    | 1.047 |      0.879 |
| vizwiz      |      144 | visionzip | 1.029 |      0.994 |

### Mean retention over benchmarks (subset=all)

| method    |    36 |    64 |   144 |
|:----------|------:|------:|------:|
| dart      | 0.845 | 0.891 | 0.939 |
| divprune  | 0.913 | 0.938 | 0.964 |
| fastv     | 0.791 | 0.868 | 0.949 |
| pdrop     | 0.741 | 0.816 | 0.914 |
| pool2d    | 0.739 | 0.793 | 0.875 |
| random    | 0.836 | 0.872 | 0.913 |
| visionzip | 0.904 | 0.943 | 0.973 |

## 3. Rank change all -> nonblind (H3 main test)

| bench       |   budget |   kendall_tau |   tau_lo |   tau_hi |   reversed_pairs |   spread_all |   spread_nonblind | best_all   | best_nonblind   | in_rank_test   |
|:------------|---------:|--------------:|---------:|---------:|-----------------:|-------------:|------------------:|:-----------|:----------------|:---------------|
| ai2d        |      144 |         0.619 |    0.000 |    0.878 |                0 |        0.023 |             0.055 | visionzip  | visionzip       | True           |
| ai2d        |       64 |         0.390 |   -0.048 |    0.810 |                0 |        0.026 |             0.096 | visionzip  | visionzip       | True           |
| ai2d        |       36 |         0.238 |   -0.143 |    0.714 |                0 |        0.032 |             0.087 | random     | visionzip       | True           |
| chartqa     |      144 |         0.905 |    0.488 |    1.000 |                0 |        0.047 |             0.056 | visionzip  | visionzip       | False          |
| chartqa     |       64 |         1.000 |    0.619 |    1.000 |                0 |        0.047 |             0.056 | divprune   | divprune        | False          |
| chartqa     |       36 |         1.000 |    0.714 |    1.000 |                0 |        0.044 |             0.054 | divprune   | divprune        | False          |
| gqa         |      144 |         0.905 |    0.524 |    1.000 |                0 |        0.037 |             0.048 | random     | random          | True           |
| gqa         |       64 |         0.905 |    0.619 |    1.000 |                0 |        0.077 |             0.117 | divprune   | divprune        | True           |
| gqa         |       36 |         1.000 |    0.781 |    1.000 |                0 |        0.106 |             0.163 | divprune   | divprune        | True           |
| mmbench     |      144 |         0.810 |    0.468 |    1.000 |                0 |        0.039 |             0.060 | fastv      | visionzip       | True           |
| mmbench     |       64 |         0.905 |    0.619 |    1.000 |                0 |        0.085 |             0.133 | divprune   | visionzip       | True           |
| mmbench     |       36 |         1.000 |    0.714 |    1.000 |                0 |        0.130 |             0.194 | divprune   | divprune        | True           |
| mme         |      144 |         0.810 |    0.524 |    1.000 |                0 |        0.058 |             0.078 | divprune   | divprune        | True           |
| mme         |       64 |         0.950 |    0.619 |    1.000 |                0 |        0.102 |             0.153 | visionzip  | divprune        | True           |
| mme         |       36 |         0.905 |    0.714 |    1.000 |                0 |        0.142 |             0.223 | divprune   | divprune        | True           |
| mmstar      |      144 |         0.905 |    0.000 |    0.902 |                0 |        0.029 |             0.048 | visionzip  | visionzip       | True           |
| mmstar      |       64 |         0.878 |    0.333 |    1.000 |                0 |        0.051 |             0.064 | random     | random          | True           |
| mmstar      |       36 |         0.905 |    0.429 |    1.000 |                0 |        0.061 |             0.079 | random     | visionzip       | True           |
| ocrbench    |      144 |         1.000 |    0.524 |    1.000 |                0 |        0.064 |             0.065 | visionzip  | visionzip       | False          |
| ocrbench    |       64 |         1.000 |    0.878 |    1.000 |                0 |        0.111 |             0.111 | visionzip  | visionzip       | False          |
| ocrbench    |       36 |         1.000 |    0.810 |    1.000 |                0 |        0.115 |             0.114 | visionzip  | visionzip       | False          |
| pope        |      144 |         0.976 |    0.619 |    1.000 |                0 |        0.083 |             0.126 | divprune   | divprune        | True           |
| pope        |       64 |         1.000 |    0.905 |    1.000 |                0 |        0.178 |             0.267 | divprune   | divprune        | True           |
| pope        |       36 |         1.000 |    0.810 |    1.000 |                0 |        0.250 |             0.363 | divprune   | divprune        | True           |
| realworldqa |      144 |         0.781 |    0.143 |    0.905 |                0 |        0.065 |             0.093 | visionzip  | visionzip       | True           |
| realworldqa |       64 |         0.810 |    0.429 |    1.000 |                0 |        0.073 |             0.125 | visionzip  | visionzip       | True           |
| realworldqa |       36 |         0.905 |    0.390 |    0.976 |                0 |        0.071 |             0.122 | visionzip  | visionzip       | True           |
| scienceqa   |      144 |         0.150 |   -0.668 |    0.668 |                0 |        0.006 |             0.062 | dart       | visionzip       | True           |
| scienceqa   |       64 |         0.619 |    0.048 |    0.810 |                0 |        0.021 |             0.119 | pdrop      | visionzip       | True           |
| scienceqa   |       36 |         0.488 |   -0.048 |    0.810 |                0 |        0.022 |             0.112 | visionzip  | visionzip       | True           |
| seedbench   |      144 |         0.810 |    0.524 |    1.000 |                0 |        0.055 |             0.087 | divprune   | divprune        | True           |
| seedbench   |       64 |         0.905 |    0.683 |    1.000 |                0 |        0.086 |             0.141 | divprune   | divprune        | True           |
| seedbench   |       36 |         0.905 |    0.810 |    1.000 |                0 |        0.117 |             0.177 | divprune   | divprune        | True           |
| textvqa     |      144 |         1.000 |    0.781 |    1.000 |                0 |        0.158 |             0.163 | fastv      | fastv           | False          |
| textvqa     |       64 |         1.000 |    0.810 |    1.000 |                0 |        0.258 |             0.270 | visionzip  | visionzip       | False          |
| textvqa     |       36 |         1.000 |    0.905 |    1.000 |                0 |        0.283 |             0.298 | visionzip  | visionzip       | False          |
| vizwiz      |      144 |        -0.429 |   -0.619 |    0.238 |                3 |        0.036 |             0.036 | pool2d     | visionzip       | True           |
| vizwiz      |       64 |         0.333 |   -0.195 |    0.619 |                0 |        0.032 |             0.120 | divprune   | visionzip       | True           |
| vizwiz      |       36 |         0.524 |    0.238 |    0.810 |                0 |        0.048 |             0.137 | divprune   | visionzip       | True           |

Benchmarks in the test: reversed significant pairs = 3; median tau = 0.892


## 4. Answer flips vs vanilla (H4)

| bench       | cond          |   acc_delta |   flip_rate |   gain |   loss |
|:------------|:--------------|------------:|------------:|-------:|-------:|
| ai2d        | dart_144      |      -0.021 |       0.196 |  0.055 |  0.076 |
| ai2d        | dart_36       |      -0.016 |       0.281 |  0.086 |  0.102 |
| ai2d        | dart_64       |      -0.019 |       0.253 |  0.073 |  0.093 |
| ai2d        | divprune_144  |      -0.009 |       0.206 |  0.061 |  0.070 |
| ai2d        | divprune_36   |      -0.005 |       0.276 |  0.087 |  0.093 |
| ai2d        | divprune_64   |      -0.004 |       0.245 |  0.078 |  0.082 |
| ai2d        | fastv_144     |      -0.006 |       0.125 |  0.038 |  0.044 |
| ai2d        | fastv_36      |      -0.030 |       0.276 |  0.076 |  0.106 |
| ai2d        | fastv_64      |      -0.020 |       0.205 |  0.059 |  0.079 |
| ai2d        | pdrop_144     |      -0.016 |       0.151 |  0.042 |  0.058 |
| ai2d        | pdrop_36      |      -0.025 |       0.291 |  0.084 |  0.110 |
| ai2d        | pdrop_64      |      -0.019 |       0.227 |  0.067 |  0.086 |
| ai2d        | pool2d_144    |      -0.011 |       0.271 |  0.085 |  0.096 |
| ai2d        | pool2d_36     |      -0.020 |       0.338 |  0.103 |  0.123 |
| ai2d        | pool2d_64     |      -0.012 |       0.312 |  0.099 |  0.111 |
| ai2d        | random_144    |      -0.003 |       0.228 |  0.072 |  0.076 |
| ai2d        | random_36     |       0.002 |       0.303 |  0.102 |  0.100 |
| ai2d        | random_64     |       0.002 |       0.280 |  0.092 |  0.091 |
| ai2d        | visionzip_144 |       0.002 |       0.195 |  0.065 |  0.064 |
| ai2d        | visionzip_36  |      -0.013 |       0.270 |  0.083 |  0.097 |
| ai2d        | visionzip_64  |       0.006 |       0.235 |  0.086 |  0.080 |
| chartqa     | dart_144      |      -0.013 |       0.361 |  0.020 |  0.033 |
| chartqa     | dart_36       |      -0.036 |       0.560 |  0.025 |  0.061 |
| chartqa     | dart_64       |      -0.025 |       0.494 |  0.025 |  0.050 |
| chartqa     | divprune_144  |      -0.014 |       0.466 |  0.029 |  0.043 |
| chartqa     | divprune_36   |      -0.024 |       0.613 |  0.036 |  0.060 |
| chartqa     | divprune_64   |      -0.016 |       0.549 |  0.036 |  0.051 |
| chartqa     | fastv_144     |      -0.020 |       0.398 |  0.023 |  0.043 |
| chartqa     | fastv_36      |      -0.056 |       0.599 |  0.017 |  0.073 |
| chartqa     | fastv_64      |      -0.038 |       0.522 |  0.021 |  0.059 |
| chartqa     | pdrop_144     |      -0.018 |       0.444 |  0.027 |  0.045 |
| chartqa     | pdrop_36      |      -0.060 |       0.614 |  0.017 |  0.076 |
| chartqa     | pdrop_64      |      -0.042 |       0.555 |  0.022 |  0.064 |
| chartqa     | pool2d_144    |      -0.053 |       0.619 |  0.018 |  0.072 |
| chartqa     | pool2d_36     |      -0.068 |       0.723 |  0.020 |  0.087 |
| chartqa     | pool2d_64     |      -0.063 |       0.704 |  0.021 |  0.085 |
| chartqa     | random_144    |      -0.028 |       0.528 |  0.029 |  0.057 |
| chartqa     | random_36     |      -0.048 |       0.661 |  0.026 |  0.074 |
| chartqa     | random_64     |      -0.045 |       0.616 |  0.024 |  0.069 |
| chartqa     | visionzip_144 |      -0.006 |       0.403 |  0.029 |  0.035 |
| chartqa     | visionzip_36  |      -0.031 |       0.613 |  0.033 |  0.064 |
| chartqa     | visionzip_64  |      -0.017 |       0.545 |  0.038 |  0.055 |
| gqa         | dart_144      |      -0.046 |       0.199 |  0.039 |  0.086 |
| gqa         | dart_36       |      -0.098 |       0.321 |  0.057 |  0.155 |
| gqa         | dart_64       |      -0.081 |       0.275 |  0.048 |  0.129 |
| gqa         | divprune_144  |      -0.019 |       0.162 |  0.041 |  0.060 |
| gqa         | divprune_36   |      -0.053 |       0.252 |  0.054 |  0.107 |
| gqa         | divprune_64   |      -0.036 |       0.217 |  0.052 |  0.088 |
| gqa         | fastv_144     |      -0.049 |       0.214 |  0.047 |  0.097 |
| gqa         | fastv_36      |      -0.138 |       0.393 |  0.059 |  0.197 |
| gqa         | fastv_64      |      -0.099 |       0.314 |  0.052 |  0.151 |
| gqa         | pdrop_144     |      -0.052 |       0.228 |  0.049 |  0.101 |
| gqa         | pdrop_36      |      -0.159 |       0.423 |  0.058 |  0.216 |
| gqa         | pdrop_64      |      -0.113 |       0.332 |  0.051 |  0.164 |
| gqa         | pool2d_144    |      -0.028 |       0.208 |  0.053 |  0.082 |
| gqa         | pool2d_36     |      -0.086 |       0.342 |  0.066 |  0.151 |
| gqa         | pool2d_64     |      -0.066 |       0.303 |  0.066 |  0.132 |
| gqa         | random_144    |      -0.015 |       0.176 |  0.046 |  0.061 |
| gqa         | random_36     |      -0.063 |       0.285 |  0.059 |  0.122 |
| gqa         | random_64     |      -0.037 |       0.239 |  0.056 |  0.093 |
| gqa         | visionzip_144 |      -0.029 |       0.168 |  0.037 |  0.067 |
| gqa         | visionzip_36  |      -0.074 |       0.289 |  0.054 |  0.128 |
| gqa         | visionzip_64  |      -0.044 |       0.233 |  0.049 |  0.093 |
| mmbench     | dart_144      |      -0.040 |       0.109 |  0.022 |  0.062 |
| mmbench     | dart_36       |      -0.081 |       0.206 |  0.038 |  0.119 |
| mmbench     | dart_64       |      -0.058 |       0.165 |  0.032 |  0.089 |
| mmbench     | divprune_144  |      -0.023 |       0.105 |  0.028 |  0.051 |
| mmbench     | divprune_36   |      -0.046 |       0.170 |  0.043 |  0.088 |
| mmbench     | divprune_64   |      -0.032 |       0.138 |  0.037 |  0.070 |
| mmbench     | fastv_144     |      -0.012 |       0.072 |  0.020 |  0.032 |
| mmbench     | fastv_36      |      -0.111 |       0.233 |  0.034 |  0.145 |
| mmbench     | fastv_64      |      -0.047 |       0.156 |  0.037 |  0.085 |
| mmbench     | pdrop_144     |      -0.028 |       0.100 |  0.022 |  0.050 |
| mmbench     | pdrop_36      |      -0.146 |       0.279 |  0.036 |  0.181 |
| mmbench     | pdrop_64      |      -0.069 |       0.179 |  0.033 |  0.102 |
| mmbench     | pool2d_144    |      -0.051 |       0.172 |  0.036 |  0.088 |
| mmbench     | pool2d_36     |      -0.176 |       0.351 |  0.051 |  0.228 |
| mmbench     | pool2d_64     |      -0.118 |       0.277 |  0.045 |  0.163 |
| mmbench     | random_144    |      -0.017 |       0.117 |  0.038 |  0.054 |
| mmbench     | random_36     |      -0.052 |       0.208 |  0.053 |  0.105 |
| mmbench     | random_64     |      -0.043 |       0.175 |  0.045 |  0.088 |
| mmbench     | visionzip_144 |      -0.014 |       0.103 |  0.034 |  0.048 |
| mmbench     | visionzip_36  |      -0.048 |       0.181 |  0.044 |  0.092 |
| mmbench     | visionzip_64  |      -0.033 |       0.144 |  0.037 |  0.070 |
| mme         | dart_144      |      -0.051 |       0.180 |  0.030 |  0.082 |
| mme         | dart_36       |      -0.128 |       0.304 |  0.053 |  0.182 |
| mme         | dart_64       |      -0.093 |       0.252 |  0.040 |  0.133 |
| mme         | divprune_144  |      -0.011 |       0.200 |  0.045 |  0.056 |
| mme         | divprune_36   |      -0.043 |       0.270 |  0.056 |  0.099 |
| mme         | divprune_64   |      -0.031 |       0.225 |  0.056 |  0.087 |
| mme         | fastv_144     |      -0.024 |       0.123 |  0.032 |  0.056 |
| mme         | fastv_36      |      -0.136 |       0.320 |  0.062 |  0.198 |
| mme         | fastv_64      |      -0.083 |       0.241 |  0.050 |  0.133 |
| mme         | pdrop_144     |      -0.037 |       0.141 |  0.034 |  0.071 |
| mme         | pdrop_36      |      -0.184 |       0.361 |  0.061 |  0.246 |
| mme         | pdrop_64      |      -0.115 |       0.270 |  0.052 |  0.168 |
| mme         | pool2d_144    |      -0.069 |       0.289 |  0.043 |  0.112 |
| mme         | pool2d_36     |      -0.164 |       0.417 |  0.059 |  0.222 |
| mme         | pool2d_64     |      -0.133 |       0.350 |  0.055 |  0.188 |
| mme         | random_144    |      -0.038 |       0.208 |  0.036 |  0.075 |
| mme         | random_36     |      -0.056 |       0.356 |  0.067 |  0.122 |
| mme         | random_64     |      -0.043 |       0.263 |  0.059 |  0.102 |
| mme         | visionzip_144 |      -0.021 |       0.201 |  0.036 |  0.057 |
| mme         | visionzip_36  |      -0.047 |       0.256 |  0.058 |  0.105 |
| mme         | visionzip_64  |      -0.031 |       0.233 |  0.051 |  0.082 |
| mmstar      | dart_144      |      -0.022 |       0.215 |  0.050 |  0.072 |
| mmstar      | dart_36       |      -0.038 |       0.351 |  0.077 |  0.115 |
| mmstar      | dart_64       |      -0.034 |       0.285 |  0.062 |  0.096 |
| mmstar      | divprune_144  |      -0.008 |       0.249 |  0.062 |  0.070 |
| mmstar      | divprune_36   |      -0.033 |       0.367 |  0.086 |  0.119 |
| mmstar      | divprune_64   |      -0.028 |       0.330 |  0.080 |  0.108 |
| mmstar      | fastv_144     |      -0.019 |       0.164 |  0.036 |  0.055 |
| mmstar      | fastv_36      |      -0.056 |       0.326 |  0.067 |  0.123 |
| mmstar      | fastv_64      |      -0.037 |       0.253 |  0.055 |  0.092 |
| mmstar      | pdrop_144     |      -0.021 |       0.197 |  0.043 |  0.065 |
| mmstar      | pdrop_36      |      -0.061 |       0.361 |  0.078 |  0.139 |
| mmstar      | pdrop_64      |      -0.046 |       0.271 |  0.053 |  0.099 |
| mmstar      | pool2d_144    |      -0.027 |       0.373 |  0.088 |  0.115 |
| mmstar      | pool2d_36     |      -0.079 |       0.464 |  0.097 |  0.175 |
| mmstar      | pool2d_64     |      -0.055 |       0.440 |  0.096 |  0.151 |
| mmstar      | random_144    |      -0.012 |       0.271 |  0.069 |  0.081 |
| mmstar      | random_36     |      -0.018 |       0.375 |  0.098 |  0.116 |
| mmstar      | random_64     |      -0.004 |       0.349 |  0.099 |  0.103 |
| mmstar      | visionzip_144 |       0.002 |       0.249 |  0.067 |  0.065 |
| mmstar      | visionzip_36  |      -0.027 |       0.365 |  0.089 |  0.117 |
| mmstar      | visionzip_64  |      -0.018 |       0.336 |  0.088 |  0.106 |
| ocrbench    | dart_144      |      -0.026 |       0.700 |  0.012 |  0.038 |
| ocrbench    | dart_36       |      -0.079 |       0.879 |  0.010 |  0.089 |
| ocrbench    | dart_64       |      -0.049 |       0.815 |  0.013 |  0.062 |
| ocrbench    | divprune_144  |      -0.025 |       0.739 |  0.008 |  0.033 |
| ocrbench    | divprune_36   |      -0.056 |       0.869 |  0.015 |  0.071 |
| ocrbench    | divprune_64   |      -0.036 |       0.818 |  0.013 |  0.049 |
| ocrbench    | fastv_144     |      -0.020 |       0.684 |  0.014 |  0.034 |
| ocrbench    | fastv_36      |      -0.109 |       0.885 |  0.009 |  0.118 |
| ocrbench    | fastv_64      |      -0.073 |       0.845 |  0.009 |  0.082 |
| ocrbench    | pdrop_144     |      -0.072 |       0.783 |  0.012 |  0.084 |
| ocrbench    | pdrop_36      |      -0.158 |       0.926 |  0.004 |  0.162 |
| ocrbench    | pdrop_64      |      -0.135 |       0.897 |  0.004 |  0.139 |
| ocrbench    | pool2d_144    |      -0.079 |       0.860 |  0.007 |  0.086 |
| ocrbench    | pool2d_36     |      -0.144 |       0.951 |  0.004 |  0.148 |
| ocrbench    | pool2d_64     |      -0.110 |       0.932 |  0.011 |  0.121 |
| ocrbench    | random_144    |      -0.062 |       0.801 |  0.011 |  0.073 |
| ocrbench    | random_36     |      -0.114 |       0.917 |  0.006 |  0.120 |
| ocrbench    | random_64     |      -0.090 |       0.867 |  0.011 |  0.101 |
| ocrbench    | visionzip_144 |      -0.015 |       0.689 |  0.013 |  0.028 |
| ocrbench    | visionzip_36  |      -0.043 |       0.853 |  0.015 |  0.058 |
| ocrbench    | visionzip_64  |      -0.024 |       0.801 |  0.016 |  0.040 |
| pope        | dart_144      |      -0.072 |       0.115 |  0.021 |  0.093 |
| pope        | dart_36       |      -0.156 |       0.211 |  0.028 |  0.184 |
| pope        | dart_64       |      -0.112 |       0.163 |  0.025 |  0.138 |
| pope        | divprune_144  |       0.011 |       0.059 |  0.035 |  0.024 |
| pope        | divprune_36   |      -0.007 |       0.093 |  0.043 |  0.050 |
| pope        | divprune_64   |       0.002 |       0.078 |  0.040 |  0.038 |
| pope        | fastv_144     |      -0.057 |       0.102 |  0.023 |  0.079 |
| pope        | fastv_36      |      -0.222 |       0.283 |  0.030 |  0.252 |
| pope        | fastv_64      |      -0.153 |       0.208 |  0.027 |  0.180 |
| pope        | pdrop_144     |      -0.065 |       0.113 |  0.024 |  0.089 |
| pope        | pdrop_36      |      -0.256 |       0.320 |  0.032 |  0.288 |
| pope        | pdrop_64      |      -0.176 |       0.236 |  0.030 |  0.206 |
| pope        | pool2d_144    |      -0.022 |       0.078 |  0.028 |  0.050 |
| pope        | pool2d_36     |      -0.100 |       0.184 |  0.042 |  0.142 |
| pope        | pool2d_64     |      -0.068 |       0.136 |  0.034 |  0.102 |
| pope        | random_144    |      -0.022 |       0.076 |  0.027 |  0.049 |
| pope        | random_36     |      -0.081 |       0.147 |  0.033 |  0.114 |
| pope        | random_64     |      -0.048 |       0.108 |  0.030 |  0.078 |
| pope        | visionzip_144 |      -0.025 |       0.066 |  0.021 |  0.046 |
| pope        | visionzip_36  |      -0.089 |       0.155 |  0.033 |  0.122 |
| pope        | visionzip_64  |      -0.049 |       0.102 |  0.026 |  0.076 |
| realworldqa | dart_144      |      -0.041 |       0.226 |  0.065 |  0.106 |
| realworldqa | dart_36       |      -0.077 |       0.308 |  0.080 |  0.157 |
| realworldqa | dart_64       |      -0.063 |       0.264 |  0.073 |  0.136 |
| realworldqa | divprune_144  |      -0.038 |       0.208 |  0.067 |  0.105 |
| realworldqa | divprune_36   |      -0.073 |       0.276 |  0.073 |  0.146 |
| realworldqa | divprune_64   |      -0.054 |       0.254 |  0.076 |  0.129 |
| realworldqa | fastv_144     |      -0.034 |       0.196 |  0.054 |  0.088 |
| realworldqa | fastv_36      |      -0.111 |       0.367 |  0.089 |  0.200 |
| realworldqa | fastv_64      |      -0.085 |       0.297 |  0.075 |  0.159 |
| realworldqa | pdrop_144     |      -0.030 |       0.201 |  0.056 |  0.086 |
| realworldqa | pdrop_36      |      -0.112 |       0.361 |  0.084 |  0.196 |
| realworldqa | pdrop_64      |      -0.090 |       0.307 |  0.075 |  0.165 |
| realworldqa | pool2d_144    |      -0.093 |       0.280 |  0.072 |  0.165 |
| realworldqa | pool2d_36     |      -0.136 |       0.396 |  0.092 |  0.227 |
| realworldqa | pool2d_64     |      -0.118 |       0.344 |  0.082 |  0.200 |
| realworldqa | random_144    |      -0.080 |       0.237 |  0.054 |  0.133 |
| realworldqa | random_36     |      -0.124 |       0.358 |  0.084 |  0.208 |
| realworldqa | random_64     |      -0.099 |       0.319 |  0.080 |  0.179 |
| realworldqa | visionzip_144 |      -0.027 |       0.192 |  0.064 |  0.092 |
| realworldqa | visionzip_36  |      -0.065 |       0.295 |  0.086 |  0.152 |
| realworldqa | visionzip_64  |      -0.044 |       0.259 |  0.084 |  0.128 |
| scienceqa   | dart_144      |       0.005 |       0.092 |  0.037 |  0.032 |
| scienceqa   | dart_36       |       0.006 |       0.148 |  0.058 |  0.052 |
| scienceqa   | dart_64       |       0.005 |       0.112 |  0.043 |  0.038 |
| scienceqa   | divprune_144  |       0.000 |       0.100 |  0.035 |  0.035 |
| scienceqa   | divprune_36   |       0.001 |       0.148 |  0.054 |  0.053 |
| scienceqa   | divprune_64   |       0.000 |       0.126 |  0.045 |  0.045 |
| scienceqa   | fastv_144     |       0.003 |       0.052 |  0.021 |  0.018 |
| scienceqa   | fastv_36      |      -0.016 |       0.141 |  0.045 |  0.060 |
| scienceqa   | fastv_64      |       0.001 |       0.101 |  0.037 |  0.036 |
| scienceqa   | pdrop_144     |       0.004 |       0.084 |  0.032 |  0.028 |
| scienceqa   | pdrop_36      |      -0.004 |       0.171 |  0.062 |  0.066 |
| scienceqa   | pdrop_64      |       0.009 |       0.129 |  0.051 |  0.042 |
| scienceqa   | pool2d_144    |      -0.001 |       0.153 |  0.055 |  0.056 |
| scienceqa   | pool2d_36     |      -0.011 |       0.240 |  0.087 |  0.099 |
| scienceqa   | pool2d_64     |      -0.011 |       0.211 |  0.071 |  0.083 |
| scienceqa   | random_144    |       0.003 |       0.117 |  0.046 |  0.043 |
| scienceqa   | random_36     |       0.002 |       0.186 |  0.073 |  0.070 |
| scienceqa   | random_64     |      -0.009 |       0.163 |  0.057 |  0.065 |
| scienceqa   | visionzip_144 |       0.000 |       0.091 |  0.035 |  0.035 |
| scienceqa   | visionzip_36  |       0.006 |       0.123 |  0.047 |  0.041 |
| scienceqa   | visionzip_64  |       0.002 |       0.105 |  0.041 |  0.038 |
| seedbench   | dart_144      |      -0.062 |       0.224 |  0.052 |  0.115 |
| seedbench   | dart_36       |      -0.142 |       0.378 |  0.073 |  0.215 |
| seedbench   | dart_64       |      -0.106 |       0.306 |  0.064 |  0.170 |
| seedbench   | divprune_144  |      -0.029 |       0.172 |  0.050 |  0.079 |
| seedbench   | divprune_36   |      -0.073 |       0.275 |  0.066 |  0.139 |
| seedbench   | divprune_64   |      -0.060 |       0.223 |  0.056 |  0.117 |
| seedbench   | fastv_144     |      -0.057 |       0.191 |  0.043 |  0.101 |
| seedbench   | fastv_36      |      -0.169 |       0.419 |  0.079 |  0.247 |
| seedbench   | fastv_64      |      -0.109 |       0.324 |  0.070 |  0.178 |
| seedbench   | pdrop_144     |      -0.084 |       0.241 |  0.048 |  0.132 |
| seedbench   | pdrop_36      |      -0.183 |       0.441 |  0.080 |  0.263 |
| seedbench   | pdrop_64      |      -0.129 |       0.351 |  0.069 |  0.198 |
| seedbench   | pool2d_144    |      -0.076 |       0.283 |  0.068 |  0.143 |
| seedbench   | pool2d_36     |      -0.190 |       0.437 |  0.074 |  0.264 |
| seedbench   | pool2d_64     |      -0.146 |       0.373 |  0.070 |  0.215 |
| seedbench   | random_144    |      -0.052 |       0.198 |  0.047 |  0.099 |
| seedbench   | random_36     |      -0.103 |       0.328 |  0.074 |  0.176 |
| seedbench   | random_64     |      -0.070 |       0.271 |  0.069 |  0.139 |
| seedbench   | visionzip_144 |      -0.035 |       0.196 |  0.054 |  0.089 |
| seedbench   | visionzip_36  |      -0.109 |       0.344 |  0.075 |  0.184 |
| seedbench   | visionzip_64  |      -0.070 |       0.273 |  0.068 |  0.138 |
| textvqa     | dart_144      |      -0.039 |       0.280 |  0.021 |  0.060 |
| textvqa     | dart_36       |      -0.168 |       0.540 |  0.022 |  0.191 |
| textvqa     | dart_64       |      -0.094 |       0.416 |  0.025 |  0.119 |
| textvqa     | divprune_144  |      -0.045 |       0.355 |  0.034 |  0.079 |
| textvqa     | divprune_36   |      -0.098 |       0.484 |  0.038 |  0.136 |
| textvqa     | divprune_64   |      -0.075 |       0.435 |  0.040 |  0.115 |
| textvqa     | fastv_144     |      -0.026 |       0.257 |  0.026 |  0.052 |
| textvqa     | fastv_36      |      -0.165 |       0.536 |  0.027 |  0.192 |
| textvqa     | fastv_64      |      -0.085 |       0.416 |  0.033 |  0.118 |
| textvqa     | pdrop_144     |      -0.069 |       0.344 |  0.024 |  0.093 |
| textvqa     | pdrop_36      |      -0.231 |       0.641 |  0.022 |  0.254 |
| textvqa     | pdrop_64      |      -0.149 |       0.505 |  0.026 |  0.175 |
| textvqa     | pool2d_144    |      -0.184 |       0.586 |  0.029 |  0.214 |
| textvqa     | pool2d_36     |      -0.357 |       0.807 |  0.011 |  0.367 |
| textvqa     | pool2d_64     |      -0.308 |       0.750 |  0.018 |  0.326 |
| textvqa     | random_144    |      -0.157 |       0.536 |  0.033 |  0.191 |
| textvqa     | random_36     |      -0.268 |       0.705 |  0.021 |  0.289 |
| textvqa     | random_64     |      -0.222 |       0.641 |  0.026 |  0.248 |
| textvqa     | visionzip_144 |      -0.028 |       0.292 |  0.028 |  0.057 |
| textvqa     | visionzip_36  |      -0.074 |       0.441 |  0.036 |  0.110 |
| textvqa     | visionzip_64  |      -0.050 |       0.370 |  0.037 |  0.087 |
| vizwiz      | dart_144      |       0.021 |       0.150 |  0.049 |  0.028 |
| vizwiz      | dart_36       |       0.026 |       0.266 |  0.087 |  0.060 |
| vizwiz      | dart_64       |       0.018 |       0.216 |  0.066 |  0.049 |
| vizwiz      | divprune_144  |       0.020 |       0.214 |  0.068 |  0.048 |
| vizwiz      | divprune_36   |       0.027 |       0.267 |  0.086 |  0.059 |
| vizwiz      | divprune_64   |       0.024 |       0.236 |  0.077 |  0.053 |
| vizwiz      | fastv_144     |       0.007 |       0.115 |  0.033 |  0.026 |
| vizwiz      | fastv_36      |       0.001 |       0.248 |  0.069 |  0.068 |
| vizwiz      | fastv_64      |       0.008 |       0.195 |  0.057 |  0.050 |
| vizwiz      | pdrop_144     |       0.001 |       0.182 |  0.044 |  0.043 |
| vizwiz      | pdrop_36      |      -0.021 |       0.322 |  0.080 |  0.102 |
| vizwiz      | pdrop_64      |      -0.008 |       0.267 |  0.069 |  0.076 |
| vizwiz      | pool2d_144    |       0.037 |       0.255 |  0.090 |  0.053 |
| vizwiz      | pool2d_36     |      -0.003 |       0.362 |  0.105 |  0.108 |
| vizwiz      | pool2d_64     |       0.011 |       0.338 |  0.105 |  0.095 |
| vizwiz      | random_144    |       0.025 |       0.226 |  0.073 |  0.048 |
| vizwiz      | random_36     |       0.022 |       0.295 |  0.095 |  0.073 |
| vizwiz      | random_64     |       0.021 |       0.278 |  0.086 |  0.065 |
| vizwiz      | visionzip_144 |       0.016 |       0.183 |  0.056 |  0.041 |
| vizwiz      | visionzip_36  |       0.018 |       0.272 |  0.082 |  0.064 |
| vizwiz      | visionzip_64  |       0.012 |       0.246 |  0.072 |  0.060 |

![acc all](figures/acc_all.png)

![acc nonblind](figures/acc_nonblind.png)

![acc difficult](figures/acc_difficult.png)

![tau](figures/rank_tau.png)