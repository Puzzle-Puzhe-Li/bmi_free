function varargout = plot_skeleton(mode, varargin)
%PLOT_SKELETON MATLAB entry point for skeleton visualization (called from the Python MATLAB Engine)
%
% In a MATLAB function file, only the "first function in the file" can be
% called directly from outside (including the Python MATLAB Engine); the rest
% can only be called internally within the same file (local functions). Here
% the mode argument does the dispatch: Python always calls this function and
% the first argument mode decides whether to run 'grid' (single frames also
% go through here, with n_rows=n_cols=1) or 'animation'.
%
% Architecture notes (refactoring points):
%   All the "draw the cage environment" logic (axis range / floor grid /
%   poles / walls / view / lighting) is consolidated into the local function
%   plot_cage(); all the "draw the skeleton body" logic (points / lines /
%   triangular faces) is consolidated into the local function
%   plot_skeleton_core() (since this file is already named plot_skeleton, a
%   local function cannot share that name, hence the _core suffix).
%     - plot_skeleton_grid      : calls plot_cage + plot_skeleton_core once per subplot.
%     - plot_skeleton_animation : calls plot_cage + plot_skeleton_core once to
%       build the scene, then updates the XData/YData/ZData/Vertices of the
%       graphics handles returned by plot_skeleton_core directly in the loop
%       instead of rebuilding the figure each frame (faster).
%   Both functional functions declare their parameters with an arguments block
%   (required positional args + name-value optional args) instead of manual
%   nargin checks -- adding/removing parameters later only requires editing the
%   arguments block, not adjusting each nargin check and default chain.
%
% Usage (normally called automatically by skeleton.py; no manual call needed):
%
%   fig = plot_skeleton('grid', V_all, edges, faces, bounds_all, titles, ...
%                        keypoint_names, n_rows, n_cols, Name, Value, ...)
%
%   plot_skeleton('animation', V_all, edges, faces, bounds, keypoint_names, ...
%                 fps, filename, Name, Value, ...)   (no return value)
%
% Name-Value parameters common to both modes are documented in plot_cage():
%   'show_floor', 'show_poles', 'show_walls', 'show_axis', 'view'
%   (plus the skeleton drawing options color_limb, marker_keypoint, vert_color,
%    vert_size, line_width, leg_ratio, face_color, face_alpha, edge_color)

switch mode
    case 'grid'
        varargout{1} = plot_skeleton_grid(varargin{:});
    case 'animation'
        plot_skeleton_animation(varargin{:});
    otherwise
        error('plot_skeleton:UnknownMode', ...
            'unknown mode: %s, choose ''grid'' / ''animation''', mode);
end

end


%% ============================================================
%  Two top-level functions: grid (including single frame) / animation
%% ============================================================

function fig = plot_skeleton_grid(V_all, edges, faces, bounds_all, titles, keypoint_names, n_rows, n_cols, opts)
%PLOT_SKELETON_GRID single-frame / multi-frame grid plotting (tiledlayout subplots)
%
% Single-frame case: pass V_all as [1 x N x 3] with n_rows=n_cols=1; internally
% it shares the same logic as the multi-frame grid (the same for loop), just
% with exactly one subplot and no tiledlayout.
%
% Inputs (all indices are 1-based; the Python side has already converted from 0-based):
%   V_all      : T x N x 3 double, per-frame keypoint coordinates (T=1 means a single frame)
%   edges      : M x 2 double, line vertex indices; pass [] when there are no lines
%   faces      : F x 3 double, triangular face vertex indices (auto-detected from edges); pass [] when none
%   bounds_all : T x 6 double, each frame's [xmin xmax ymin ymax zmin zmax];
%                [] uses plot_cage's default cage range for every frame
%   titles     : 1 x T cell, title for each subplot; {} adds no titles
%   keypoint_names: 1 x N cell of char, keypoint names (one per column of V_all);
%                used to classify midline/left/right keypoints and limbs by name
%   n_rows, n_cols : grid row/column count (usually 1, 1 when T=1; tiledlayout only
%                    uses the first T cells from nexttile, extra cells are left blank)
%
% Name-Value parameters (stored in the opts struct):
%   visible     : logical, whether to show the figure window, default true
%   show_floor  : logical, whether to draw the floor grid, default false
%   show_poles  : logical, whether to draw the cage climbing poles, default false
%   show_walls  : logical, whether to draw the wall grid lines + F/L labels, default false
%   show_axis   : logical, whether to show the axis frame, default true
%   view        : 1 x 2 [az, el]; [] uses plot_cage's default view
%   color_limb  : logical, color left/right limbs blue/red, default false
%   marker_keypoint: logical, distinct markers for midline/left/right keypoints
%   vert_color  : N x 3 keypoint RGB ([] = black); vert_size : keypoint marker size
%   line_width  : edge line width; leg_ratio : leg-edge width multiplier
%   face_color / face_alpha / edge_color : triangular-face appearance
%
% Output:
%   fig : figure handle, so the Python side can continue with savefig / exportgraphics etc.

arguments
    V_all (:,:,:) double
    edges (:,2) double = zeros(0,2)
    faces (:,3) double = zeros(0,3)
    bounds_all (:,6) double = zeros(0,6)
    titles (1,:) cell = {}
    keypoint_names (1,:) cell = {}
    n_rows (1,1) double {mustBePositive, mustBeInteger} = 1
    n_cols (1,1) double {mustBePositive, mustBeInteger} = 1
    opts struct = struct
end

n = size(V_all, 1);
fig = figure('Color', 'w', 'Visible', get(opts, 'visible', true));

if n_rows == 1 && n_cols == 1
    ax_list = {axes(fig)};
else
    tl = tiledlayout(fig, n_rows, n_cols, 'TileSpacing', 'compact', 'Padding', 'compact');
    ax_list = arrayfun(@(~) nexttile(tl), 1:n, 'UniformOutput', false);
end

for k = 1:n
    ax = ax_list{k};
    V = squeeze(V_all(k, :, :));
    if isvector(V)
        V = reshape(V, [], 3);  % squeeze may collapse to a row/column vector when there is only 1 keypoint; fix the shape
    end

    if ~isempty(bounds_all)
        b = bounds_all(k, :);
    else
        b = [];
    end
    opts.bound = b;

    plot_cage(ax, opts);
    camzoom(ax, 1.3);
    plot_skeleton_core(ax, V, edges, faces, keypoint_names, opts);

    if ~isempty(titles) && k <= numel(titles) && ~isempty(titles{k})
        title(ax, titles{k}, 'Interpreter', 'none');
    end
end

end


function plot_skeleton_animation(V_all, edges, faces, bounds, keypoint_names, fps, filename, opts)
%PLOT_SKELETON_ANIMATION generate a skeleton animation video
%
% Build the scene only once (one plot_cage + one plot_skeleton_core to get the
% graphics handles), then update the XData/YData/ZData/Vertices of those
% handles in the loop (instead of redrawing every frame), then write the video;
% the whole animation needs only one MATLAB Engine call.
%
% Inputs (all indices are 1-based; the Python side has already converted from 0-based):
%   V_all      : T x N x 3 double, per-frame keypoint coordinates
%   edges      : M x 2 double, line indices; pass [] when none
%   faces      : F x 3 double, triangular face indices; pass [] when none
%   bounds     : 1 x 6 double, axis range (fixed during the animation); [] uses the default
%   keypoint_names: 1 x N cell of char, keypoint names (one per column of V_all);
%                used to classify midline/left/right keypoints and limbs by name
%   fps        : frame rate, default 30
%   filename   : output mp4 file path, default 'animation.mp4'
%
% Name-Value parameters (same as plot_skeleton_grid):
%   visible, show_floor, show_poles, show_walls, show_axis, view,
%   color_limb, marker_keypoint, vert_color, vert_size, line_width,
%   leg_ratio, face_color, face_alpha, edge_color

arguments
    V_all (:,:,:) double
    edges (:,2) double = zeros(0,2)
    faces (:,3) double = zeros(0,3)
    bounds (1,:) double = []
    keypoint_names (1,:) cell = {}
    fps (1,1) double {mustBePositive} = 30
    filename (1,:) char = 'animation.mp4'
    opts.visible (1,1) logical = true
    opts.show_floor (1,1) logical = false
    opts.show_poles (1,1) logical = false
    opts.show_walls (1,1) logical = false
    opts.show_axis (1,1) logical = true
    opts.view (1,2) double = [150, 10]
    opts.vert_color (:,3) double = zeros(0,3)
    opts.vert_size (1,1) double = 20
    opts.color_limb (1,1) logical = false
    opts.marker_keypoint (1,1) logical = false
    opts.line_width (1,1) double = 1
    opts.leg_ratio (1,1) double = 3
    opts.face_color = 'w'
    opts.face_alpha (1,1) double = 0.7
    opts.edge_color = 'k'
end

numFrames = size(V_all, 1);

v = VideoWriter(filename, 'MPEG-4');
v.FrameRate = fps;
open(v);

fig = figure('Color', 'w', 'Visible', opts.visible);
ax = axes(fig);
opts.bound = bounds;
plot_cage(ax, opts);

V0 = squeeze(V_all(1, :, :));
[hVerts, hEdges, hFaces] = plot_skeleton_core(ax, V0, edges, faces, keypoint_names, opts);

for frame = 1:numFrames
    V = squeeze(V_all(frame, :, :));

    hVerts.XData = V(:,1);
    hVerts.YData = V(:,2);
    hVerts.ZData = V(:,3);

    for i = 1:size(edges,1)
        pts = V(edges(i,:), :);
        hEdges(i).XData = pts(:,1);
        hEdges(i).YData = pts(:,2);
        hEdges(i).ZData = pts(:,3);
    end

    if ~isempty(faces)
        hFaces.Vertices = V;
    end

    drawnow;
    frameImage = getframe(fig);
    writeVideo(v, frameImage);
end

close(v);
fprintf('video saved as %s\n', filename);

end


%% ============================================================
%  Shared drawing utilities: plot_cage / plot_skeleton_core
%% ============================================================

function ax = plot_cage(ax, opts)
%PLOT_CAGE draw a uniform "training cage" style environment on the given axes
%  (axis range / floor grid / poles / wall grid / view / lighting)
%
%   ax = plot_cage()                  create a new axes on a new figure and draw the cage
%   ax = plot_cage(ax)                draw the cage on an existing axes (default appearance)
%   ax = plot_cage(ax, 'bounds', b, 'show_floor', true, ...)
%
% Shared by plot_skeleton_grid (called once per subplot) and
% plot_skeleton_animation (called once to build the scene), ensuring the cage
% looks exactly the same in all scenes.
%
% Input:
%   ax : target axes handle; [] or omitted creates a new figure + axes
%
% Name-Value parameters:
%   bound       : 1x6 [xmin xmax ymin ymax zmin zmax]; [] uses the default cage range
%   show_floor  : logical, whether to draw the floor grid, default false
%   show_poles  : logical, whether to draw the cage climbing poles, default false
%   show_walls  : logical, whether to draw the wall grid lines + F/L labels, default false
%   show_axis   : logical, whether to show the axis frame, default true
%   view        : 1x2 [az, el] (same definition as MATLAB's built-in view(az,el));
%                 [] uses the default [150, 10]

arguments
    ax = []
    opts struct = struct
    % opts.bounds double = []
    % opts.show_floor (1,1) logical = false
    % opts.show_poles (1,1) logical = false
    % opts.show_walls (1,1) logical = false
    % opts.show_axis (1,1) logical = true
    % opts.view (1,2) double = [150, 10]
end

if isempty(ax)
    ax = axes(figure('Color', 'w'));
    rotate3d on;
end

bounds = get(opts, 'bound', [-5, 75, -5, 105, -5, 105]);

axes(ax); hold on; axis equal;
set(ax, 'Color', [.97 .97 .97]);

xlabel(''); xticks(bounds(1:2)); xticklabels([]); xlim(bounds(1:2));
ylabel(''); yticks(bounds(3:4)); yticklabels([]); ylim(bounds(3:4));
zlabel(''); zticks(bounds(5:6)); zticklabels([]); zlim(bounds(5:6));


view(get(opts, 'view', [150, 10]));

lighting gouraud;       % interpolated lighting
material dull;          % material
camlight headlight;     % light from the camera direction
camlight left;          % auxiliary light

if get(opts, 'show_poles', false)
    plot_cage_poles();
end
if get(opts, 'show_floor', false)
    plot_cage_floor();
end
if get(opts, 'show_walls', false)
    text(45, 135, 0, 'F');
    text(95, 60, 0, 'L');
    grid on;
end
if ~get(opts, 'show_axis', true)
    axis off;
end

end


function plot_cage_poles()
%PLOT_CAGE_POLES draw the training cage's climbing poles (on the current axes gca)
%
% Coordinates come from the commented-out "cage poles" code block in
% viz_kinetics.m; they are fixed geometry for a specific experimental rig and
% do not change with the data / bounds.

barstyles = {'LineWidth', 1, 'Color', [.8 .8 .8], 'Marker', 'o', 'MarkerSize', 2};
plot3([0 70], [10, 10], [15 15], barstyles{:});
plot3([0 70], [12, 12], [15 15], barstyles{:});
plot3([0 70], [10, 10], [70 70], barstyles{:});
plot3([0 70], [50, 50], [90 90], barstyles{:});
plot3([0 70], [90, 90], [70 70], barstyles{:});

end


function plot_cage_floor(xlim_range, ylim_range, nx, ny)
%PLOT_CAGE_FLOOR draw the floor grid (on the current axes gca)
%
%   plot_cage_floor()                                defaults taken from the commented code in viz_kinetics.m
%   plot_cage_floor(xlim_range, ylim_range, nx, ny)  custom range and grid density
%
% xlim_range, ylim_range : 1x2, the floor's range in x/y, default [0 70] / [0 100]
% nx, ny                 : grid line density (linspace point count), default 8 / 11

arguments
    xlim_range (1,2) double = [0, 70]
    ylim_range (1,2) double = [0, 100]
    nx (1,1) double {mustBePositive, mustBeInteger} = 8
    ny (1,1) double {mustBePositive, mustBeInteger} = 11
end

x = linspace(xlim_range(1), xlim_range(2), nx);
y = linspace(ylim_range(1), ylim_range(2), ny);
[X, Y] = meshgrid(x, y);
Z = zeros(size(X));
surf(X, Y, Z, 'FaceColor', 'none', 'EdgeColor', [.8, .8, .8]);

end


function [hVerts, hEdges, hFaces] = plot_skeleton_core(ax, V, edges, faces, keypoint_names, opts)
%PLOT_SKELETON_CORE draw the skeleton body (points + lines + triangular faces) on the given axes
%
%   [hVerts, hEdges, hFaces] = plot_skeleton_core(ax, V, edges, faces, keypoint_names, opts)
%
% Shared by plot_skeleton_grid (called once per subplot) and
% plot_skeleton_animation (called once, then updates the returned handles in the loop).
%
% Input:
%   ax          : target axes handle
%   V           : N x 3 vertex coordinate matrix
%   edges       : M x 2 line vertex index matrix; pass [] when none
%   faces       : F x 3 triangular face vertex index matrix; pass [] when none
%   keypoint_names : 1 x N cell of char, keypoint names (one per column of V); used to
%                 classify midline / left / right keypoints and limbs by name
%
% Output (graphics object handles, updated in the animation loop):
%   hVerts : vertex scatter3 handle (a 1x3 cell when marker_keypoint is enabled)
%   hEdges : line plot3 handle array (empty gobjects array when there are no edges)
%   hFaces : triangular face patch handle ([] when there are no faces)

arguments
    ax
    V (:,3) double
    edges (:,2) double = zeros(0,2)
    faces (:,3) double = zeros(0,3)
    keypoint_names (1,:) cell = {}
    opts struct = struct
end

axes(ax); hold(ax, 'on');

if isempty(keypoint_names)
    keypoint_names = arrayfun(@(k) sprintf('J%d', k), 1:size(V, 1), 'UniformOutput', false);
end
[left_idx, right_idx, mid_idx] = classify_keypoints(keypoint_names);
leg_idx = find(contains(keypoint_names, 'Hip') | contains(keypoint_names, 'Knee') | contains(keypoint_names, 'Ankle'));

c = get(opts, 'vert_color', []);
if isempty(c), c = zeros(size(V, 1), 3); end

if get(opts, 'marker_keypoint', false)
    hVerts1 = scatter3(ax, V(mid_idx,1), V(mid_idx,2), V(mid_idx,3), get(opts, 'vert_size', 10), c(mid_idx, :), 'filled', 'd');
    hVerts2 = scatter3(ax, V(left_idx,1), V(left_idx,2), V(left_idx,3), get(opts, 'vert_size', 30), c(left_idx, :), 'filled', '<');
    hVerts3 = scatter3(ax, V(right_idx,1), V(right_idx,2), V(right_idx,3), get(opts, 'vert_size', 30), c(right_idx, :), 'filled', '>');
    hVerts = {hVerts1, hVerts2, hVerts3};
else
    hVerts = scatter3(ax, V(:,1), V(:,2), V(:,3), get(opts, 'vert_size', 20), c(:, :), 'filled', 'o');
end

hEdges = gobjects(size(edges,1), 1);
for i = 1:size(edges,1)
    e = edges(i,:);
    edge_color = get(opts, 'edge_color', 'k');
    if get(opts, 'color_limb', false)
        if all(ismember(e, left_idx))
            edge_color = [31, 119, 180] / 255;
        elseif all(ismember(e, right_idx))
            edge_color = [214, 39, 40] / 255;
        end
    end

    lw = get(opts, 'line_width', 1);
    if any(ismember(e, leg_idx))
        lw = lw * get(opts, 'leg_ratio', 3);
    end

    pts = V(e, :);
    hEdges(i) = plot3(ax, pts(:,1), pts(:,2), pts(:,3), 'Color', edge_color, 'LineWidth', lw);
end

hFaces = [];
fc = get(opts, 'face_color', 'w');
if ischar(fc) && startsWith(fc, '#')
    fc = hex2rgb_local(fc);
end
if ~isempty(faces)
    hFaces = patch(ax, 'Vertices', V, 'Faces', faces, ...
        'FaceColor', fc, ...
        'FaceAlpha', get(opts, 'face_alpha', 0.7), ...
        'EdgeColor', get(opts, 'edge_color', 'k'));
end

end


function [left_idx, right_idx, mid_idx] = classify_keypoints(keypoint_names)
%CLASSIFY_KEYPOINTS split keypoint indices into left / right / midline by name suffix.
%   Keypoints ending with "(L)" / "(R)" are left / right; the rest are midline.
left_idx = find(contains(keypoint_names, '(L)'));
right_idx = find(contains(keypoint_names, '(R)'));
mid_idx = find(~(contains(keypoint_names, '(L)') | contains(keypoint_names, '(R)')));
end


function v = get(opts, k, default)
if isfield(opts, k), v = opts.(k); else, v=default; end
end

function rgb = hex2rgb_local(hex)
hex = erase(hex, '#');
rgb = [hex2dec(hex(1:2)), hex2dec(hex(3:4)), hex2dec(hex(5:6))] / 255;
end