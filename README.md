# ANPR-System
Automatic Number Plate Recognigation System
clc;
clear;
close;

// -------------------- USER SETTINGS --------------------
image_path = "D:/Quantum_Heaven/car_new.jpg";        // path to your input image
templates_dir = "D:/Quantum_Heaven/templates/";     // folder with templates 0.png-9.png and A-Z.png
template_size = [42,24];                       // height x width for template resizing
// -------------------- PARAMETERS --------------------
min_plate_area = 500;    // minimum blob area to consider as a plate
max_plate_area = 50000;   // maximum blob area
//------------------------------------------------------
                        // max area for plate blob
debug_figures = %t;                            // set to %f to turn off intermediate figures
//--------------------------------------------------------
clc;
clear;
close;


image_path = "D:\Quantum_Heaven\car_new.jpg";
I = imread(image_path);

if I == [] then
    disp("Error: Could not read image. Please check the path.");
    return;
end

scf(1);
imshow(I);
title("Original Image");


I_gray = rgb2gray(I);
scf(2);
imshow(I_gray);
title("Grayscale Image");

//
h = fspecial("gaussian", 5, 1.5);
I_filtered = imfilter(I_gray, h);

scf(3);
imshow(I_filtered);
title("Gaussian Filtered Image");


I_edges = edge(I_filtered, "canny");
scf(4);
imshow(I_edges);
title("Edges Detected");


StructureElement = imcreatese("rect", 5, 2);
I_dilated = imdilate(I_edges, StructureElement);


I_filled = imfill(I_dilated);

scf(5);
imshow(I_filled);
title("Dilated + Filled Image");


I_plate_region = I_gray .* I_filled;
scf(6);
imshow(I_plate_region);
title("Isolated Number Plate Region");

[ObjectImage, n] = imlabel(I_filled);
[Area, BB] = imblobprop(ObjectImage); 

// -------------------- PARAMETERS --------------------
min_plate_area = 500;    // minimum blob area to consider as a plate
max_plate_area = 50000;   // maximum blob area
aspect_min = 1.5;
aspect_max = 8.0;
//------------------------------------------------------
  disp("Blob areas found: " + string(Area));

// Filter blobs by area & aspect ratio
candidates = [];
for i = 1:n
    a = Area(i);
    if size(candidates,"r") == 0 then
    disp("No candidate plate found in this frame.");
    continue;  // skip this frame (for live camera) or return/error (for static image)
end

best_idx = candidates(1);  // safe now

    bb = BB(i,:);
    aspect = bb(3)/bb(4); // width/height
    if a >= min_plate_area & a <= max_plate_area & aspect > 2 & aspect < 7 then
    candidates = [candidates; i];
end

end

if size(candidates,"*") == 0 then
    error("No candidate plate region found. Adjust min/max area or aspect ratio.");
end

// Pick the largest area candidate
best_idx = candidates(1);
best_area = Area(best_idx);
for k = 2:size(candidates,"r")
    i = candidates(k);
    if Area(i) > best_area then
        best_area = Area(i);
        best_idx = i;
    end
end

plate_bb = BB(best_idx,:);
x = plate_bb(1); y = plate_bb(2); w = plate_bb(3); h = plate_bb(4);

// Crop plate
r1 = max(1, round(y));
r2 = min(size(I_gray,1), round(y+h-1));
c1 = max(1, round(x));
c2 = min(size(I_gray,2), round(x+w-1));
Plate = I_gray(r1:r2, c1:c2);
scf(7); imshow(Plate); title("Cropped Plate");

// --------- 3. BINARIZE PLATE ----------------------
try
    level = imgraythresh(Plate);
    BW_plate = im2bw(Plate, level);
catch
    t = median(Plate(:));
    BW_plate = Plate < t;
end
// ensure characters are foreground
if mean(BW_plate(:)) > 0.5 then BW_plate = ~BW_plate; end

// Clean small noise
se2 = imcreatese("rect",2,2);
BW_plate = imopen(BW_plate,se2);
BW_plate = imclose(BW_plate,imcreatese("rect",3,3));
BW_plate = imfill(BW_plate);
scf(8); imshow(BW_plate); title("Binarized Plate");

// --------- 4. CHARACTER SEGMENTATION -------------
[Lchars, nchars] = imlabel(BW_plate);
[AreaC, BBC] = imblobprop(Lchars);

// Filter character blobs by size/aspect ratio
char_candidates = [];
for i = 1:nchars
    a = AreaC(i);
    bb = BBC(i,:);
    aspectC = bb(3)/bb(4);
    if a>50 & a<5000 & aspectC>0.2 & aspectC<1.2 then
        char_candidates = [char_candidates; i];
    end
end

if size(char_candidates,"r") == 0 then
    error("No characters found on plate. Tune binarization/filtering.");
end

// Sort characters left-to-right
bboxes = [];
for k = 1:size(char_candidates,"r")
    i = char_candidates(k);
    bboxes = [bboxes; BBC(i,:) i];
end
[~ order] = gsort(bboxes(:,1),'g','i');
bboxes = bboxes(order,:);

// --------- 5. LOAD TEMPLATES ---------------------
templates = struct();
chars_list = [];
// digits 0-9
for d = 0:9
    fname = templates_dir + string(d) + ".png";
    if fileexists(fname) then
        T = imread(fname);
        if size(T,"c")==3 then T = rgb2gray(T); end
        Tbw = im2bw(im2double(T), imgraythresh(T));
        Tresized = imresize(Tbw, template_size);
        templates(string(d)) = Tresized;
        chars_list = [chars_list; string(d)];
    end
end
// letters A-Z
for code = ascii("A"):ascii("Z")
    ch = char(code);
    fname = templates_dir + ch + ".png";
    if fileexists(fname) then
        T = imread(fname);
        if size(T,"c")==3 then T = rgb2gray(T); end
        Tbw = im2bw(im2double(T), imgraythresh(T));
        Tresized = imresize(Tbw, template_size);
        templates(ch) = Tresized;
        chars_list = [chars_list; ch];
    end
end

if length(chars_list) == 0 then
    error("No templates found. Add 0-9 and A-Z template images in templates_dir.");
end

// --------- 6. CHARACTER RECOGNITION -------------
function score = ncc_score(T,C)
    T = double(T); C = double(C);
    T0 = T - mean(T(:));
    C0 = C - mean(C(:));
    score = sum(T0(:).*C0(:)) / (sqrt(sum(T0(:).^2)*sum(C0(:).^2)) + %eps);
endfunction

recognized = "";
for k = 1:size(bboxes,"r")
    bb = bboxes(k,1:4);
    r1 = max(1, round(bb(2)));
    r2 = min(size(BW_plate,1), round(bb(2)+bb(4)-1));
    c1 = max(1, round(bb(1)));
    c2 = min(size(BW_plate,2), round(bb(1)+bb(3)-1));
    cand = BW_plate(r1:r2, c1:c2);
    cand_resized = imresize(cand, template_size);
    
    best_char = '?';
    best_score = -1e9;
    for j = 1:size(chars_list,"r")
        ch = chars_list(j);
        T = templates(ch);
        s = ncc_score(T, cand_resized);
        if s > best_score then
            best_score = s;
            best_char = ch;
        end
    end
    recognized = recognized + best_char;
end

disp("Recognized plate: " + recognized);

// Draw bounding boxes on plate
Plate_rgb = cat(3,Plate,Plate,Plate);
for k = 1:size(bboxes,"r")
    bb = bboxes(k,1:4);
    Plate_rgb = drawrectangle(Plate_rgb, bb, "r", 2);
end
scf(9); imshow(Plate_rgb); title("Detected Characters & Plate");
