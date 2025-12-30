package inputOutput;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import java.io.FileReader;
import java.io.IOException;
import java.io.Reader;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.logging.Logger;
import java.util.stream.Collectors;

/**
 * This class reads in a 'CSV-file containing a variation of tools and
 * coordinates of their position in a room.  It files them, so the different
 * variable can be allocated to each single tool
 *
 * @author
 */
public class CSVFileReader extends AbstractTrackingDataSource {
    private static final int exceptionNumber = 0;
    private int recordNumber = 0;
    private final List<String> toolNames;
    private boolean repeatMode = false;
    private final List<CSVRecord> records;

    private static final Logger logger = Logger.getLogger(CSVFileReader.class.getName());

    /** Debug CSV parsing (log first/last sample pos+quat). Enable via: -Digt.csv.debug=true */
    private static final boolean DEBUG_CSV =
            Boolean.parseBoolean(System.getProperty("igt.csv.debug", "true"));

    private boolean didLogEndpoints = false;

    /**
     * Constructs a CSVFileReader from a Reader object.
     *
     * @param reader The reader to use.
     * @throws IOException
     */
    public CSVFileReader(final Reader reader) throws IOException {
        CSVFormat format = CSVFormat.DEFAULT    // first use the default csv format
                .builder().setDelimiter(';')    // file uses ';' instead of ','
                .setHeader()
                .setAllowMissingColumnNames(true)
                .build();         // file has a header
        CSVParser csvFile = new CSVParser(reader, format);
        records = csvFile.getRecords();

        // gets the names of all tools based on the TimeStamp header
        String header = "TimeStamp_";
        toolNames = csvFile.getHeaderNames()
                .stream()
                .filter(s -> s.startsWith(header))
                .map(s -> s.substring(header.length()))
                .collect(Collectors.toList());

        // One-time evidence log: do we actually have quaternion columns and are they non-identity?
        if (DEBUG_CSV && !records.isEmpty() && !toolNames.isEmpty()) {
            tryLogFirstAndLastSamples(csvFile.getHeaderNames());
        }
    }

    /**
     * Constructs a CSVFileReader by reading a file from the filesystem.
     *
     * @param path The path to read.
     * @throws IOException If the file does not exist.
     */
    public CSVFileReader(final String path) throws IOException {
        this(new FileReader(path));
    }

    public static int getExceptionNumber() {
        return exceptionNumber;
    }

    public boolean isRepeatModeOn() {
        return repeatMode;
    }

    public void setRepeatMode(boolean repeatMode) {
        this.repeatMode = repeatMode;
    }

    public List<String> getToolNames() {
        return toolNames;
    }

    /**
     * this returns an ArrayList containing as many tools as are listed in the
     * CSV-file: when the CSV-file contains two tools then the method returns
     * an ArrayList containing the objects of two tools
     *
     * @return ArrayList of tools
     */
    public ArrayList<TempTool> update() {
        tempToolList = new ArrayList<>(toolNames.size());
        if (recordNumber >= records.size() && repeatMode) {
            recordNumber = 0;
        } else if (recordNumber >= records.size()) {
            return tempToolList;
        }

        CSVRecord currentRecord = records.get(recordNumber);
        for (String toolName : toolNames) {
            tempToolList.add(parseTool(currentRecord, toolName));
        }
        recordNumber += 1;
        return tempToolList;
    }

    @Override
    public void closeConnection() {}

    /** Rewind playback to the beginning (record 0). */
    public void restart() {
        this.recordNumber = 0;
    }

    private TempTool parseTool(final CSVRecord record, final String toolName) {
        String[] headers = {"TimeStamp_", "Valid_", "X_", "Y_", "Z_",
                "QX_", "QY_", "QZ_", "QR_"};
        TempTool t = new TempTool();

        double[] data = Arrays.stream(headers)
                .map(s -> s + toolName)
                .map(h -> safeGet(record, h))
                .mapToDouble(CSVFileReader::parseDoubleRelaxed)
                .toArray();

        t.setData(data[0], data[1], data[2], data[3], data[4], data[5],
                data[6], data[7], data[8], toolName);
        return t;
    }

    private String safeGet(CSVRecord record, String header) {
        try {
            return record.get(header);
        } catch (Exception e) {
            // Missing column: return empty so parseDoubleRelaxed -> 0.0
            if (DEBUG_CSV) {
                logger.fine(() -> "[CSV] Missing column '" + header + "' in record " + record.getRecordNumber());
            }
            return "";
        }
    }

    private static double parseDoubleRelaxed(String s) {
        if (s == null) return 0.0;
        String t = s.trim();
        if (t.isEmpty()) return 0.0;
        // tolerate comma decimals
        t = t.replace(',', '.');
        try {
            return Double.parseDouble(t);
        } catch (NumberFormatException e) {
            return 0.0;
        }
    }

    private void tryLogFirstAndLastSamples(List<String> headerNames) {
        if (didLogEndpoints) return;
        didLogEndpoints = true;

        CSVRecord first = records.get(0);
        CSVRecord last = records.get(records.size() - 1);

        logger.info(() -> String.format(java.util.Locale.US,
                "[CSV] Parsed %d records, tools=%s", records.size(), toolNames));

        // Quick header check for rotation columns
        boolean hasQuat = headerNames.stream().anyMatch(h -> h.startsWith("QX_") || h.startsWith("QR_") || h.startsWith("QW_"));
        logger.info(() -> "[CSV] headerHasQuatColumns=" + hasQuat);

        for (String tool : toolNames) {
            double fx = parseDoubleRelaxed(safeGet(first, "X_" + tool));
            double fy = parseDoubleRelaxed(safeGet(first, "Y_" + tool));
            double fz = parseDoubleRelaxed(safeGet(first, "Z_" + tool));
            double fqx = parseDoubleRelaxed(safeGet(first, "QX_" + tool));
            double fqy = parseDoubleRelaxed(safeGet(first, "QY_" + tool));
            double fqz = parseDoubleRelaxed(safeGet(first, "QZ_" + tool));
            double fqr = parseDoubleRelaxed(safeGet(first, "QR_" + tool));

            double lx = parseDoubleRelaxed(safeGet(last, "X_" + tool));
            double ly = parseDoubleRelaxed(safeGet(last, "Y_" + tool));
            double lz = parseDoubleRelaxed(safeGet(last, "Z_" + tool));
            double lqx = parseDoubleRelaxed(safeGet(last, "QX_" + tool));
            double lqy = parseDoubleRelaxed(safeGet(last, "QY_" + tool));
            double lqz = parseDoubleRelaxed(safeGet(last, "QZ_" + tool));
            double lqr = parseDoubleRelaxed(safeGet(last, "QR_" + tool));

            logger.info(() -> String.format(java.util.Locale.US,
                    "[CSV] tool=%s first pos=(%.3f,%.3f,%.3f) quat(QR,QX,QY,QZ)=(%.6f,%.6f,%.6f,%.6f)",
                    tool, fx, fy, fz, fqr, fqx, fqy, fqz));
            logger.info(() -> String.format(java.util.Locale.US,
                    "[CSV] tool=%s last  pos=(%.3f,%.3f,%.3f) quat(QR,QX,QY,QZ)=(%.6f,%.6f,%.6f,%.6f)",
                    tool, lx, ly, lz, lqr, lqx, lqy, lqz));
        }
    }

    /**
     * TODO interrupt update loop without closing app completely
     * */
    public void stopUpdate() {
    }
}
