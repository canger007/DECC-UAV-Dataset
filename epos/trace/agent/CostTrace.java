package agent;
import data.Vector;
import java.io.*;
import java.lang.reflect.*;
import java.util.*;
import java.util.zip.*;

/** Serialize actual I-EPOS send events. No changes to selection or timing. */
public class CostTrace {
  static PrintWriter log;
  static DataOutputStream packets;
  static long messages=0, bytes=0, doubles=0, compressed=0;
  static {
    try {
      log=new PrintWriter(new FileWriter("messages.csv"));
      log.println("sender,iteration,direction,dimension,element_bytes,compact_bytes,double_vector_bytes,zlib_bytes");
      packets=new DataOutputStream(new BufferedOutputStream(new FileOutputStream("messages.bin")));
      Runtime.getRuntime().addShutdownHook(new Thread(()->{
        log.close(); try { packets.close(); } catch(Exception e) {throw new RuntimeException(e);}
        System.out.println("COST_TRACE messages="+messages+" compact_bytes="+bytes+" double_vector_bytes="+doubles+" zlib_bytes="+compressed);
      }));
    } catch(Exception e) {throw new RuntimeException(e);}
  }
  public static synchronized void record(int sender,int iteration,String direction,Object message) {
    try {
      String field=direction.equals("up")?"subtreeResponse":"globalResponse";
      double[] values=((Vector)message.getClass().getField(field).get(message)).getArray();
      int width=1;
      for(double x:values) {
        if(!Double.isFinite(x)||x<0||x!=Math.rint(x)||x>65535) {width=8;break;}
        if(x>255) width=2;
      }
      ByteArrayOutputStream buffer=new ByteArrayOutputStream();
      DataOutputStream out=new DataOutputStream(buffer);
      out.writeInt(sender);out.writeInt(iteration);out.writeBoolean(direction.equals("up"));
      out.writeInt(values.length);out.writeByte(width);
      for(double x:values) {if(width==1)out.writeByte((int)x);else if(width==2)out.writeShort((int)x);else out.writeDouble(x);}
      String prefix=direction.equals("up")?"discomfort":"globalDiscomfort";
      out.writeDouble(message.getClass().getField(prefix+"Sum").getDouble(message));
      out.writeDouble(message.getClass().getField(prefix+"SumSqr").getDouble(message));
      if(direction.equals("down"))out.writeBoolean(message.getClass().getField("approved").getBoolean(message));
      for(String name:new String[]{"numAgents","cumTransmitted","cumComputed"}) {
        Field f=message.getClass().getField(name); f.setAccessible(true);out.writeInt(f.getInt(message));
      }
      out.flush();byte[] encoded=buffer.toByteArray();
      DataInputStream in=new DataInputStream(new ByteArrayInputStream(encoded));in.skipBytes(14);
      for(double x:values) {
        double y=width==1?in.readUnsignedByte():width==2?in.readUnsignedShort():in.readDouble();
        if(x!=y)throw new AssertionError("lossy codec");
      }
      ByteArrayOutputStream zbuf=new ByteArrayOutputStream();
      try(DeflaterOutputStream zout=new DeflaterOutputStream(zbuf)){zout.write(encoded);}
      log.println(sender+","+iteration+","+direction+","+values.length+","+width+","+encoded.length+","+(values.length*8)+","+zbuf.size());
      packets.writeInt(encoded.length);packets.write(encoded);
      messages++;bytes+=encoded.length;doubles+=(long)values.length*8;compressed+=zbuf.size();
    } catch(Exception e) {throw new RuntimeException(e);}
  }
}
