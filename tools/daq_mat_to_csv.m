function daq_mat_to_csv(mat_path, csv_path)
% daq_mat_to_csv  Convert a MATLAB DAQ timetable .mat to a Python-style CSV.
%
%   Old thermal tests logged DAQ voltage with thermalTestDAQ.m, which saved
%   a MATLAB timetable into a .mat file. That timetable is stored as an
%   opaque MCOS object that Python cannot practically read. Run this tool in
%   MATLAB to convert such a file into a CSV identical in form to what the
%   Python recorder (record_nidaq.py) writes, so old DAQ data can be fed
%   through the new Python pipeline.
%
%   Output CSV columns (matching record_nidaq.py):
%       Time    - seconds from start of acquisition (double)
%       Voltage - measured voltage [V]
%
%   Usage:
%       daq_mat_to_csv('split_8A_20240311.mat')                 % -> split_8A_20240311.csv
%       daq_mat_to_csv('split_8A_20240311.mat', 'out.csv')
%
%   Inputs:
%       mat_path: path to a .mat file containing a timetable variable named
%           'data' (as saved by thermalTestDAQ.m).
%       csv_path: (optional) output CSV path. Defaults to mat_path with a
%           .csv extension.

    % Default the output path to the input path with a .csv extension.
    if nargin < 2 || isempty(csv_path)
        [folder, name, ~] = fileparts(mat_path);
        csv_path = fullfile(folder, name + ".csv");
    end

    % Load the saved timetable (thermalTestDAQ.m saves it under 'data').
    S = load(mat_path, 'data');
    assert(isfield(S, 'data'), ...
        "Expected a variable named 'data' in %s.", mat_path);
    tt = S.data;
    assert(istimetable(tt), ...
        "Variable 'data' is not a timetable (got %s).", class(tt));

    % Take the first variable as the voltage channel (DAQ logs one channel;
    % this mirrors how compileData_thermalTest.m picked the voltage column).
    volt_label = tt.Properties.VariableNames{1};
    if width(tt) > 1
        warning("Timetable has %d variables; using the first ('%s') " + ...
            "as Voltage.", width(tt), volt_label);
    end
    voltage = tt.(volt_label);

    % Convert the row-time (a duration) to seconds measured from the start.
    t = seconds(tt.Time);
    t = t - t(1);

    % Write a CSV with the same columns the Python recorder produces.
    out = table(t, voltage, 'VariableNames', {'Time', 'Voltage'});
    writetable(out, csv_path);

    fprintf("Wrote %d samples to %s\n", height(out), csv_path);

end
